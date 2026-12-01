"""Alineación de la señal al US y a la primera lamida después del US.

Plan, pruebas y criterios: results/data_checks/lick_alignment_plan.md
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from . import isosbestic as iso
from .paths import BEHAVIOR_DIR

SAMPLE_MS = 1000 / 15
ONSET_INDEX = 30                # muestra del inicio del CS dentro del ensayo alineado
US_MS = 2000.0
LICK_WINDOW_MS = (2000.0, 4000.0)
MIN_ILI_MS = 100.0              # mismo filtro de la libreta principal; reproduce sus histogramas de lamidas
TONE_CODES = {11: "Stim1", 12: "Stim2", 13: "Stim3", 14: "Stim4"}
TONE_BY_STIM = {"Stim1": "Big→Puff", "Stim2": "Small→None", "Stim3": "None→Small", "Stim4": "Puff→Big"}
REWARDED = ("Stim3", "Stim4")


def filter_licks(licks, min_ili=MIN_ILI_MS):
    """Conserva una lamida sólo si pasaron al menos `min_ili` ms desde la última conservada."""
    licks = np.sort(np.asarray(licks, float))
    if len(licks) == 0:
        return licks
    kept = [licks[0]]
    for t in licks[1:]:
        if t - kept[-1] >= min_ili:
            kept.append(t)
    return np.array(kept)


def read_events(genotype, animal, session):
    """Tonos (ms, código) y lamidas (ms) del archivo de conducta de la sesión."""
    files = sorted(BEHAVIOR_DIR.glob(f"{animal}_{genotype}_{session}_*.txt"))
    if not files:
        return None
    tones, licks = [], []
    with open(files[0], "r", errors="ignore") as f:
        for line in f.readlines()[1:]:
            p = line.strip().split(".")
            if len(p) < 4:
                continue
            try:
                ts, code = float(p[2]), int(p[3])
            except ValueError:
                continue
            if code in TONE_CODES:
                tones.append((ts, code))
            elif code == 1:
                licks.append(ts)
    tones.sort()
    return np.array([t for t, _ in tones]), np.array([TONE_CODES[c] for _, c in tones]), filter_licks(licks)


def match_trials(time_ms, starts, tone_t, tone_stim):
    """Empareja cada ensayo de fotometría con su tono de conducta y comprueba identidad y tiempos.

    Devuelve {stim: índices en tone_t} y el error máximo de tiempo (ms) tras ajustar los dos relojes.
    """
    rows = sorted((time_ms[s + ONSET_INDEX], stim, i) for stim, st in starts.items() for i, s in enumerate(st))
    ph_t = np.array([r[0] for r in rows])
    ph_stim = np.array([r[1] for r in rows])
    best = None
    for shift in range(len(tone_t) - len(ph_t) + 1):
        if not np.all(tone_stim[shift:shift + len(ph_t)] == ph_stim):
            continue
        x = tone_t[shift:shift + len(ph_t)]
        a, b = np.polyfit(x, ph_t, 1)
        err = np.abs(ph_t - (a * x + b)).max()
        if best is None or err < best[1]:
            best = (shift, err)
    if best is None:
        return None, np.nan
    out = {stim: np.empty(len(st), dtype=int) for stim, st in starts.items()}
    for k, (_, stim, i) in enumerate(rows):
        out[stim][i] = best[0] + k
    return out, float(best[1])


def first_lick_latency(tone_ms, licks):
    """Latencia (ms desde el inicio del CS) de la primera lamida en la ventana del US."""
    i = np.searchsorted(licks, tone_ms + LICK_WINDOW_MS[0])
    if i < len(licks) and licks[i] < tone_ms + LICK_WINDOW_MS[1]:
        return licks[i] - tone_ms
    return np.nan


PRE, POST = 7, 30               # muestras antes y después del evento (≈ −0.47 a +2.0 s)
REL_T = np.arange(-PRE, POST + 1) * SAMPLE_MS / 1000


def _event_window(sig, start, k):
    """Trazo alrededor de la muestra k, con los mismos dos z-scores del ensayo alineado al CS."""
    base = sig[start:start + iso.N_SAMPLES]
    mu1, sd1 = np.nanmean(base[iso.ALIGN_BASE]), np.nanstd(base[iso.ALIGN_BASE])
    sd1 = sd1 if sd1 > 0 else 1
    z = (base - mu1) / sd1
    mu2, sd2 = np.nanmean(z[iso.ANALYSIS_BASE]), np.nanstd(z[iso.ANALYSIS_BASE])
    sd2 = sd2 if sd2 > 0 else 1
    return ((sig[k - PRE:k + POST + 1] - mu1) / sd1 - mu2) / sd2


def build_event_traces(Data, audit):
    """Ensayos con recompensa alineados al US y a la primera lamida, en 470 y 410 limpio."""
    meta, X = [], {("us", "470"): [], ("lick", "470"): [], ("us", "clean"): [], ("lick", "clean"): []}
    up = audit[audit["session"].str.startswith("UP") & audit["session"].isin(iso.UP_SESSIONS) & audit["stim_true"].isin(REWARDED)]
    for (g, a, sk), x in up.groupby(["genotype", "animal", "session"], sort=False):
        s = Data[g][a][sk]
        c = x["conducta"].iloc[0]
        owner = a if c == "propia" else c.split("_")[0]
        licks = filter_licks(Data[g][owner][sk]["lick_times"])
        f470, f410 = np.asarray(s["470"], float), np.asarray(s["410"], float)
        clean = f410 - iso.slope(f470, f410) * f470
        for r in x.itertuples():
            lat = first_lick_latency(r.tone_t_ms, licks)
            if np.isnan(lat):
                meta.append({"genotype": g, "animal_folder": a, "animal": owner, "session": int(sk.split("_")[1]), "tone": TONE_BY_STIM[r.stim_true],
                             "latency_s": np.nan})
                continue
            k_us = r.start + ONSET_INDEX + int(round(US_MS / SAMPLE_MS))
            k_lick = r.start + ONSET_INDEX + int(round(lat / SAMPLE_MS))
            if k_lick + POST + 1 > len(f470):
                continue
            meta.append({"genotype": g, "animal_folder": a, "animal": owner, "session": int(sk.split("_")[1]), "tone": TONE_BY_STIM[r.stim_true],
                         "latency_s": (lat - US_MS) / 1000})
            for ev, k in (("us", k_us), ("lick", k_lick)):
                X[(ev, "470")].append(_event_window(f470, r.start, k))
                X[(ev, "clean")].append(_event_window(clean, r.start, k))
    m = pd.DataFrame(meta)
    excluded = int(m["latency_s"].isna().sum())
    m = m.dropna(subset=["latency_s"]).reset_index(drop=True)
    return m, {k: np.array(v) for k, v in X.items()}, excluded


def _event_times(y):
    """Tiempo y valor del trough (0–1 s) y del rebote (después del trough, hasta 2 s)."""
    idx = np.flatnonzero((REL_T >= 0) & (REL_T <= 1.0))
    i = idx[np.argmin(y[idx])]
    after = np.flatnonzero((REL_T >= REL_T[i]) & (REL_T <= 2.0))
    j = after[np.argmax(y[after])]
    return REL_T[i], REL_T[j], y[i], y[j]


def anchoring_index(meta, X_us, id_col="animal"):
    """Pendiente del tiempo de trough y rebote contra la latencia, por animal."""
    d = meta.assign(i=np.arange(len(meta)))
    d["rank"] = d.groupby([id_col, "session", "tone"])["latency_s"].rank(method="first", pct=True)
    d = d[d.groupby([id_col, "session", "tone"])["i"].transform("size") >= 6]
    d["tercile"] = np.ceil(d["rank"] * 3).astype(int).clip(1, 3)
    rows = []
    for (g, a), x in d.groupby(["genotype", id_col], sort=False):
        lat, tr, pk = [], [], []
        for _, u in x.groupby("tercile"):
            t1, t2, _, _ = _event_times(X_us[u["i"].to_numpy()].mean(axis=0))
            lat.append(u["latency_s"].mean()); tr.append(t1); pk.append(t2)
        rows.append({"genotype": g, "animal": a, "n": len(x), "lat_t1": lat[0], "lat_t3": lat[2], "b_trough": np.polyfit(lat, tr, 1)[0],
                     "b_rebote": np.polyfit(lat, pk, 1)[0]})
    return pd.DataFrame(rows)


def alignment_score(meta, X_us, X_lick, id_col="animal"):
    """Correlación media de cada ensayo con una plantilla de las otras sesiones, en 0–1.5 s tras el evento."""
    win = (REL_T >= 0) & (REL_T <= 1.5)
    rows = []
    for (g, a), x in meta.groupby(["genotype", id_col], sort=False):
        res = {"us": [], "lick": []}
        for s, u in x.groupby("session"):
            test, train = u.index.to_numpy(), x.index[x["session"] != s].to_numpy()
            if len(train) < 10:
                continue
            for ev, Y in (("us", X_us), ("lick", X_lick)):
                tpl = Y[train][:, win].mean(axis=0)
                tpl = (tpl - tpl.mean()) / tpl.std()
                y = Y[test][:, win]
                z = (y - y.mean(axis=1, keepdims=True)) / np.where(y.std(axis=1, keepdims=True) > 0, y.std(axis=1, keepdims=True), 1)
                res[ev].append(float((z @ tpl).mean() / win.sum()))
        rows.append({"genotype": g, "animal": a, "r_us": np.mean(res["us"]), "r_lick": np.mean(res["lick"])})
    t = pd.DataFrame(rows)
    t["dif"] = t["r_lick"] - t["r_us"]
    return t


def decide(index, score, feature):
    """Regla de decisión del plan para un genotipo y un evento (`b_trough` o `b_rebote`)."""
    from scipy import stats
    b = index[feature].to_numpy()
    p0, p1 = stats.ttest_1samp(b, 0).pvalue, stats.ttest_1samp(b, 1).pvalue
    p_score = stats.ttest_1samp(score["dif"], 0).pvalue
    d = score["dif"].mean()
    if p0 < .05 and p1 >= .05 and p_score < .05 and d > 0:
        verdict = "anclado a la lamida"
    elif p1 < .05 and p0 >= .05 and p_score < .05 and d < 0:
        verdict = "anclado al US"
    else:
        verdict = "mixto o no determinado"
    return {"indice": b.mean(), "ic_bajo": stats.t.interval(.95, len(b) - 1, b.mean(), stats.sem(b))[0],
            "ic_alto": stats.t.interval(.95, len(b) - 1, b.mean(), stats.sem(b))[1], "p_vs_0": p0, "p_vs_1": p1,
            "r_us": score["r_us"].mean(), "r_lamida": score["r_lick"].mean(), "dif_r": d, "p_plantilla": p_score,
            "lick_mejor": int((score["dif"] > 0).sum()), "n": len(b), "decision": verdict}


def session_lick_metrics(meta, X, id_col="animal"):
    """T2P y trough por animal × sesión × tono, con el trazo promedio alineado al evento."""
    rows = []
    d = meta.assign(i=np.arange(len(meta)))
    for (g, a, s, t), x in d.groupby(["genotype", id_col, "session", "tone"], sort=False):
        t1, t2, tr, pk = _event_times(X[x["i"].to_numpy()].mean(axis=0))
        rows.append({"genotype": g, "animal": a, "session": s, "tone": t, "trough": tr, "peak": pk, "t2p": pk - tr, "n_ensayos": len(x)})
    return pd.DataFrame(rows)


def trial_table(Data):
    """Latencia por ensayo de los tonos con recompensa y control de calidad del emparejamiento."""
    rows, qc = [], []
    for g, animals in iso.ANIMALS.items():
        for a in animals:
            for sk in iso.UP_SESSIONS:
                s = Data[g].get(a, {}).get(sk)
                if not s or "aligned_470" not in s:
                    continue
                ev = read_events(g, a, sk)
                if ev is None:
                    qc.append({"genotype": g, "animal": a, "session": sk, "status": "sin archivo de conducta"})
                    continue
                v = iso.session_info(s)
                idx, err = match_trials(np.asarray(s["Time"], float), v["starts"], ev[0], ev[1])
                if idx is None:
                    qc.append({"genotype": g, "animal": a, "session": sk, "status": "no empareja"})
                    continue
                qc.append({"genotype": g, "animal": a, "session": sk, "status": "ok", "err_ms": err})
                for stim in REWARDED:
                    for k, j in enumerate(idx[stim]):
                        rows.append({"genotype": g, "animal": a, "session": int(sk.split("_")[1]), "stim": stim,
                                     "tone": TONE_BY_STIM[stim], "trial": k, "start": int(v["starts"][stim][k]),
                                     "latency_ms": first_lick_latency(ev[0][j], ev[2])})
    return pd.DataFrame(rows), pd.DataFrame(qc)
