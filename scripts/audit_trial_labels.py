"""Verifica la identidad de los ensayos de fotometría en todas las sesiones UP.

1. Con archivo .txt: empareja cada pulso con el tono real por tiempo.
2. Sin .txt: lo recupera con las lamidas e histogramas de Data.pkl, método validado en las sesiones con .txt.
3. Si una sesión no coincide con su propia conducta, la compara con la del resto de los animales ese día.

Escribe results/data_checks/label_audit_*.csv. No modifica Data.pkl.
"""
import os
import re
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ach import isosbestic as iso
from ach import trial_labels as tl
from ach.io import load_data_pkl
from ach.lick_alignment import read_events
from ach.paths import RESULTS_DIR

OUT = RESULTS_DIR / "data_checks"
MIN_SIM = 0.70      # similitud mediana de histogramas para aceptar que pulsos y conducta son la misma sesión


def job(a):
    key, p, rec = a
    r = tl.recover_from_record(p, rec)
    if r is None:
        return key, None
    return key, r


def main():
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 240, "display.max_columns", 30, "display.max_rows", 120)
    Data = load_data_pkl()
    P, R = {}, {}
    for g, animals in iso.ANIMALS.items():
        for a in animals:
            for sk in sorted(k for k in Data[g].get(a, {}) if re.fullmatch(r"(AQ|UP)_\d+", k)):
                s = Data[g][a][sk]
                if "aligned_470" in s:
                    P[(g, a, sk)] = tl.pulses(s)
                    if "behavioral_analysis" in s and "lick_times" in s:
                        R[(g, a, sk)] = tl.behavior_record(s)
    with ProcessPoolExecutor(max_workers=24) as ex:
        own = dict(ex.map(job, [(k, P[k], R[k]) for k in P if k in R], chunksize=1))

    rows, trials = [], []
    time_truth = {}
    for k, p in P.items():
        ev = read_events(*k)
        if ev is not None:
            idx, res, _, _ = tl.match_by_time(p["tp"], ev[0])
            time_truth[k] = (idx, ev[1])
    val = []
    for k, (idx, _) in time_truth.items():
        r = own.get(k)
        if r is None or (idx >= 0).mean() < .9:
            continue
        ok = idx >= 0
        val.append({"session": "_".join(k), "acuerdo": float((r["path"][ok] == idx[ok]).mean()), "sim": r["sim_median"]})
    V = pd.DataFrame(val)
    V.to_csv(OUT / "label_audit_validation.csv", index=False)
    print(f"Validación contra el tiempo real: {len(V)} sesiones, acuerdo mediano {V.acuerdo.median():.3f}, mínimo {V.acuerdo.min():.3f}; similitud mínima {V.sim.min():.2f}")

    failed = [k for k, r in own.items() if r is None or not r["sim_median"] >= MIN_SIM]
    print("Sesiones que no coinciden con su propia conducta:", ["_".join(k) for k in failed])
    jobs = [((k, o), P[k], R[o]) for k in failed for o in R if o != k and o[2] == k[2]]
    cross = {}
    if jobs:
        with ProcessPoolExecutor(max_workers=24) as ex:
            for (k_o, r) in ex.map(job, jobs, chunksize=1):
                k, o = k_o
                if r is not None and (k not in cross or r["sim_median"] > cross[k][1]["sim_median"]):
                    cross[k] = (o, r)

    for k, p in P.items():
        g, a, sk = k
        if k not in R:
            rows.append({"genotype": g, "animal": a, "session": sk, "n_pulsos": len(p["tp"]), "estado": "sin conducta",
                         "conducta": "", "pct_mal": np.nan, "sim": np.nan, "tiene_txt": False})
            continue
        r, source = own.get(k), "propia"
        if r is None or not r["sim_median"] >= MIN_SIM:
            if k in cross and cross[k][1]["sim_median"] >= MIN_SIM:
                o, r = cross[k]
                source = f"{o[1]}_{o[2]}"
                rec = R[o]
            else:
                rows.append({"genotype": g, "animal": a, "session": sk, "n_pulsos": len(p["tp"]), "estado": "sin coincidencia",
                             "conducta": "", "pct_mal": np.nan, "sim": np.nan if r is None else r["sim_median"], "tiene_txt": k in time_truth})
                continue
        else:
            rec = R[k]
        true_stim = rec["stim"][r["path"]]
        wrong = true_stim != p["stim"]
        estado = "ok" if (source == "propia" and not wrong.any()) else "etiquetas corregidas" if source == "propia" else "conducta de otro animal"
        rows.append({"genotype": g, "animal": a, "session": sk, "n_pulsos": len(p["tp"]), "estado": estado, "conducta": source,
                     "pct_mal": 100 * wrong.mean(), "sim": r["sim_median"], "tiene_txt": k in time_truth})
        trials.append(pd.DataFrame({"genotype": g, "animal": a, "session": sk, "pulse": np.arange(len(p["tp"])),
                                    "start": p["start"], "stim_pipeline": p["stim"], "trial_pipeline": p["trial"], "stim_true": true_stim,
                                    "occurrence_true": rec["occurrence"][r["path"]], "tone_t_ms": r["tone_t"], "conducta": source}))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "label_audit_sessions.csv", index=False)
    pd.concat(trials, ignore_index=True).to_csv(OUT / "label_audit_trials.csv", index=False)
    print("\nEstado de las sesiones:")
    print(S.assign(fase=S.session.str[:2]).groupby(["fase", "genotype", "estado"]).size().unstack(fill_value=0).to_string())
    print("\nSesiones con problema:")
    print(S[S.estado != "ok"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
