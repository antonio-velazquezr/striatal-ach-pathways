"""Verifica la identidad de cada ensayo de fotometría usando el tiempo real de los tonos.

El preprocesamiento empareja el pulso i de fotometría con el tono i de conducta. Si falta un pulso, todos
los ensayos siguientes quedan con la etiqueta del tono equivocado. Aquí cada pulso se empareja con el tono
más cercano en tiempo, después de ajustar el desfase y la deriva entre los dos relojes.

No modifica Data.pkl.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from . import isosbestic as iso
from .lick_alignment import ONSET_INDEX, filter_licks, read_events

DRIFT0 = 1 - 295e-6     # deriva típica entre relojes en las sesiones sin saltos


def match_by_time(tp, tb, tol_ms=120.0):
    """Índice del tono de conducta para cada pulso de fotometría (−1 si ninguno coincide)."""
    d = (tp[:, None] - DRIFT0 * tb[None, :]).ravel()
    bins = np.arange(d.min() - 200, d.max() + 200, 100.0)
    h, e = np.histogram(d, bins=bins)
    smooth = np.convolve(h, np.ones(3), mode="same")
    b, c = DRIFT0, e[int(np.argmax(smooth))] + 50
    idx = np.full(len(tp), -1)
    for tol in (300.0, 200.0, tol_ms, tol_ms):
        pred = b * tb + c
        near = np.abs(tp[:, None] - pred[None, :]).argmin(axis=1)
        res = tp - pred[near]
        idx = np.where(np.abs(res) <= tol, near, -1)
        ok = idx >= 0
        if ok.sum() >= 10:
            b, c = np.polyfit(tb[idx[ok]], tp[ok], 1)
    pred = b * tb + c
    res = np.where(idx >= 0, tp - pred[idx], np.nan)
    return idx, res, b, c


def check_session(session, tone_t, tone_stim):
    """Compara la etiqueta del preprocesamiento con la del tono real, ensayo por ensayo."""
    v = iso.session_info(session)
    time = np.asarray(session["Time"], float)
    rows = sorted((time[s + ONSET_INDEX], stim, k, int(s)) for stim, st in v["starts"].items() for k, s in enumerate(st))
    tp = np.array([r[0] for r in rows])
    idx, res, b, c = match_by_time(tp, tone_t)
    true = np.array([tone_stim[i] if i >= 0 else "" for i in idx])
    occ = np.full(len(tp), -1)
    for stim in np.unique(tone_stim):
        where = np.flatnonzero(tone_stim == stim)
        lookup = {int(i): n for n, i in enumerate(where)}
        for j, i in enumerate(idx):
            if i in lookup:
                occ[j] = lookup[int(i)]
    return pd.DataFrame({"pulse": np.arange(len(tp)), "t_ms": tp, "start": [r[3] for r in rows], "stim_pipeline": [r[1] for r in rows],
                         "trial_pipeline": [r[2] for r in rows], "tone_index": idx, "stim_true": true, "occurrence_true": occ,
                         "residual_ms": res}), {"drift_ppm": (b - 1) * 1e6, "offset_s": c / 1000}


EDGES_1S = np.arange(-2000.0, 12001.0, 1000.0)
EDGES_200 = np.arange(-2000.0, 12001.0, 200.0)
STIM_BY_CODE = {11: "Stim1", 12: "Stim2", 13: "Stim3", 14: "Stim4"}


def pulses(session):
    """Pulsos de fotometría en orden, con la etiqueta que les dio el preprocesamiento."""
    v = iso.session_info(session)
    time = np.asarray(session["Time"], float)
    rows = sorted((time[s + ONSET_INDEX], stim, k, int(s)) for stim, st in v["starts"].items() for k, s in enumerate(st))
    return {"tp": np.array([r[0] for r in rows]), "stim": np.array([r[1] for r in rows]),
            "trial": np.array([r[2] for r in rows]), "start": np.array([r[3] for r in rows])}


def behavior_record(session):
    """Lamidas, secuencia de tonos e histogramas guardados en Data.pkl para una sesión."""
    order = np.asarray(session["stimulus_order"], int)
    hist = np.asarray(session["behavioral_analysis"]["lick_histograms"], float)
    seen = {c: 0 for c in STIM_BY_CODE}
    H, occ = [], []
    for code in order:
        n = seen[code]
        H.append(hist[code - 11, min(n, 39)])
        occ.append(n)
        seen[code] += 1
    return {"licks": filter_licks(session["lick_times"]), "stim": np.array([STIM_BY_CODE[c] for c in order]),
            "occurrence": np.array(occ), "H": np.array(H)}


def _predict(licks, times, edges):
    idx = np.searchsorted(licks, times[:, None] + edges[None, :], side="left")
    return np.diff(idx, axis=1).astype(float)


def _similarity(P, H):
    """1 − distancia L1 normalizada, de 0 a 1, entre pares de histogramas (P: n×b, H: m×b)."""
    d = np.abs(P[:, None, :] - H[None, :, :]).sum(axis=2)
    s = P.sum(axis=1, keepdims=True) + H.sum(axis=1)[None, :] + 1
    return 1 - d / s


def _window_score(P, H, w):
    n, m = len(P), len(H)
    best = np.zeros(n)
    sum_p = P.sum(axis=1)
    sum_h = H.sum(axis=1)
    for d in range(-w, w + 1):
        j = np.arange(max(0, -d), min(n, m - d))
        i = j + d
        s = 1 - np.abs(P[j] - H[i]).sum(axis=1) / (sum_p[j] + sum_h[i] + 1)
        best[j] = np.maximum(best[j], s)
    return float(best.mean())


def _monotone_path(S, w=12, stay=0.002):
    """Asigna a cada pulso una posición estrictamente creciente de la secuencia de tonos."""
    n, m = S.shape
    score = np.full((n, m), -np.inf)
    back = np.full((n, m), -1)
    pen = S - stay * np.abs(np.arange(n)[:, None] - np.arange(m)[None, :])
    mask = np.abs(np.arange(n)[:, None] - np.arange(m)[None, :]) <= w
    pen = np.where(mask, pen, -np.inf)
    score[0] = pen[0]
    for j in range(1, n):
        prev = np.r_[-np.inf, np.maximum.accumulate(score[j - 1])[:-1]]
        where = np.r_[-1, np.array([np.argmax(score[j - 1][:i + 1]) for i in range(m - 1)])]
        score[j] = prev + pen[j]
        back[j] = where
    path = np.empty(n, dtype=int)
    path[-1] = int(np.argmax(score[-1]))
    for j in range(n - 1, 0, -1):
        path[j - 1] = back[j, path[j]]
    return path


def recover_from_record(p, rec):
    """Empareja pulsos con la secuencia de tonos usando sólo lamidas e histogramas guardados."""
    tp, licks, H = p["tp"], rec["licks"], rec["H"]
    if len(licks) < 20:
        return None
    H1 = H.reshape(len(H), 14, 5).sum(axis=2)
    grid = np.arange(-260e3, 140e3, 100.0)
    scores = np.array([_window_score(_predict(licks, (tp - c) / DRIFT0, EDGES_1S), H1, 3) for c in grid])
    c0 = grid[int(np.argmax(scores))]
    best = (-1.0, DRIFT0, c0)
    for ppm in np.arange(-360, -239, 6.0):
        b = 1 + ppm * 1e-6
        center = c0 + tp.mean() * (b - DRIFT0)
        for c in center + np.arange(-700.0, 701.0, 20.0):
            s = _window_score(_predict(licks, (tp - c) / b, EDGES_200), H, 3)
            if s > best[0]:
                best = (s, b, c)
    _, b, c = best
    tone_t = (tp - c) / b
    S = _similarity(_predict(licks, tone_t, EDGES_200), H)
    path = _monotone_path(S)
    sim = S[np.arange(len(tp)), path]
    active = (H[path].sum(axis=1) > 0)
    return {"path": path, "tone_t": tone_t, "drift_ppm": (b - 1) * 1e6, "offset_s": c / 1000,
            "sim_median": float(np.median(sim[active])) if active.any() else np.nan,
            "sim_q10": float(np.quantile(sim[active], .1)) if active.any() else np.nan,
            "peak_ratio": float(scores.max() / np.median(scores))}


PHOTOMETRY_KEYS = ("Time", "470", "410", "aligned_470", "aligned_410", "time_vector")
BEHAVIOR_KEYS = ("stimulus_order", "lick_times", "behavioral_analysis")


def _relabeled(session, x):
    """Copia de la sesión con los ensayos alineados reagrupados por su tono real."""
    out = dict(session)
    al = {"470": {}, "410": {}}
    for ch in al:
        sig = np.asarray(session[ch], float)
        for stim in iso.STIMS:
            u = x[x["stim_true"] == stim].sort_values("occurrence_true")
            al[ch][stim] = iso._z(iso._segments(sig, u["start"].to_numpy()), iso.ALIGN_BASE) if len(u) else np.full((0, iso.N_SAMPLES), np.nan)
    out["aligned_470"], out["aligned_410"] = al["470"], al["410"]
    # ocurrencia real (índice dentro del tono en stimulus_order) de cada trazo alineado; permite
    # emparejar ensayo a ensayo aunque falten pulsos (ver latent_cause.build_sequence)
    out["aligned_occurrence"] = {stim: x[x["stim_true"] == stim].sort_values("occurrence_true")["occurrence_true"].to_numpy(int)
                                 for stim in iso.STIMS}
    return out


def corrected_data(Data, trials, mode="fotometria"):
    """Copia de Data con las etiquetas corregidas. No toca el original.

    Para los registros cruzados de 9475 y 9482 no se sabe qué archivo quedó con el nombre equivocado:
      mode='fotometria'  la fotometría pasa al animal cuya conducta coincide
      mode='conducta'    la fotometría se queda y se intercambia la conducta
    """
    D = {g: {a: dict(v) for a, v in animals.items()} for g, animals in Data.items()}
    source = {}
    for (g, a, sk), x in trials.groupby(["genotype", "animal", "session"], sort=False):
        fixed = _relabeled(Data[g][a][sk], x)
        c = x["conducta"].iloc[0]
        if c == "propia":
            if (x["stim_true"] != x["stim_pipeline"]).any():
                D[g][a][sk] = fixed
            continue
        other = c.split("_")[0]
        source[(g, a, sk)] = (fixed, other)
    for (g, a, sk), (fixed, other) in source.items():
        if mode == "fotometria":
            new = dict(Data[g][other][sk])
            new.update({k: fixed[k] for k in PHOTOMETRY_KEYS if k in fixed})
            D[g][other][sk] = new
        else:
            new = dict(fixed)
            new.update({k: Data[g][other][sk][k] for k in BEHAVIOR_KEYS})
            D[g][a][sk] = new
    return D


def audit(Data):
    """Tabla por sesión y por pulso para todas las sesiones UP con archivo de conducta."""
    summary, trials = [], []
    for g, animals in iso.ANIMALS.items():
        for a in animals:
            for sk in iso.UP_SESSIONS:
                s = Data[g].get(a, {}).get(sk)
                if not s or "aligned_470" not in s:
                    continue
                ev = read_events(g, a, sk)
                if ev is None:
                    summary.append({"genotype": g, "animal": a, "session": sk, "verificable": False})
                    continue
                t, info = check_session(s, ev[0], ev[1])
                matched = t["tone_index"] >= 0
                wrong = matched & (t["stim_pipeline"] != t["stim_true"])
                pipe_order = t["tone_index"].where(matched) != t["pulse"]
                summary.append({"genotype": g, "animal": a, "session": sk, "verificable": True, "n_pulsos": len(t), "n_tonos": len(ev[0]),
                                "emparejados": int(matched.sum()), "sin_tono": int((~matched).sum()), "etiqueta_mal": int(wrong.sum()),
                                "pct_mal": 100 * wrong.sum() / matched.sum(), "fuera_de_orden": int((pipe_order & matched).sum()),
                                "residuo_max_ms": float(np.nanmax(np.abs(t["residual_ms"]))), **info})
                trials.append(t.assign(genotype=g, animal=a, session=sk))
    return pd.DataFrame(summary), pd.concat(trials, ignore_index=True)
