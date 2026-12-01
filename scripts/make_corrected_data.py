"""Genera data/processed/Data_corregido.pkl: copia de Data.pkl con las etiquetas de tono corregidas.

* Sesiones con pulsos perdidos (8912 UP_2/UP_3, 8914 UP_8, 8915 UP_3): los ensayos se reagrupan por su tono real.
* 9475/9482 UP_3/UP_4: la fotometría pasa al animal cuya conducta coincide (no se sabe qué archivo se nombró mal;
  la otra opción da las mismas conclusiones).
* Todo lo demás queda idéntico, incluida la AQ_7 duplicada de 8912/8915 y 8914 AQ_6 (sin corregir).

Data.pkl no se modifica. Escribe también data/processed/Data_corregido_cambios.csv y verifica la copia
recuperando de nuevo cada sesión UP contra su propia conducta.
"""
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from ach import isosbestic as iso
from ach import trial_labels as tl
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, PROCESSED_DIR, RESULTS_DIR

AUDIT = RESULTS_DIR / "data_checks" / "label_audit_trials.csv"


def _check(a):
    key, s = a
    p, rec = tl.pulses(s), tl.behavior_record(s)
    r = tl.recover_from_record(p, rec)
    if r is None:
        return key, np.nan, np.nan
    return key, float(np.mean(rec["stim"][r["path"]] != p["stim"])), r["sim_median"]


def main():
    warnings.filterwarnings("ignore")
    Data = load_data_pkl()
    tr = pd.read_csv(AUDIT, dtype={"animal": str})
    tr = tr[tr["session"].str.startswith("UP")]
    D = tl.corrected_data(Data, tr, "fotometria")

    changes = []
    for (g, a, sk), x in tr.groupby(["genotype", "animal", "session"], sort=False):
        c = x["conducta"].iloc[0]
        n = int((x.stim_true != x.stim_pipeline).sum())
        if c == "propia" and n:
            changes.append({"genotype": g, "animal": a, "session": sk, "cambio": "ensayos reagrupados por su tono real (pulsos perdidos)",
                            "ensayos_reetiquetados": n, "ensayos": len(x), "fotometria_de": a})
        elif c != "propia":
            other = c.split("_")[0]
            changes.append({"genotype": g, "animal": other, "session": sk, "cambio": "fotometría cruzada: se movió al animal cuya conducta coincide",
                            "ensayos_reetiquetados": n, "ensayos": len(x), "fotometria_de": a})
    C = pd.DataFrame(changes).sort_values(["genotype", "animal", "session"])
    touched = set(zip(C.genotype, C.animal, C.session))
    same = all(D[g][a][sk] is Data[g][a][sk] for g in Data for a in Data[g] for sk in Data[g][a] if (g, a, sk) not in touched)
    print("Sesiones modificadas:\n" + C.to_string(index=False))
    print(f"\nResto de las sesiones sin cambios (mismo objeto que Data.pkl): {same}")

    with open(DATA_CORRECTED_PKL, "wb") as f:
        pickle.dump(D, f, protocol=pickle.HIGHEST_PROTOCOL)
    C.to_csv(PROCESSED_DIR / "Data_corregido_cambios.csv", index=False)
    print(f"Guardado: {DATA_CORRECTED_PKL} ({DATA_CORRECTED_PKL.stat().st_size / 1e6:.0f} MB)")

    # Verificación independiente sobre el archivo guardado
    D2 = load_data_pkl(DATA_CORRECTED_PKL)
    jobs = [((g, a, sk), D2[g][a][sk]) for g, animals in iso.ANIMALS.items() for a in animals for sk in iso.UP_SESSIONS
            if sk in D2[g].get(a, {}) and "aligned_470" in D2[g][a][sk] and "lick_times" in D2[g][a][sk]]
    with ProcessPoolExecutor(max_workers=24) as ex:
        res = pd.DataFrame([{"genotype": k[0], "animal": k[1], "session": k[2], "pct_mal": 100 * w, "sim": s}
                            for k, w, s in ex.map(_check, jobs, chunksize=1)])
    res.to_csv(RESULTS_DIR / "data_checks" / "Data_corregido_verificacion.csv", index=False)
    print(f"\nVerificación de {len(res)} sesiones UP contra su propia conducta:")
    print(f"  con etiquetas equivocadas: {int((res.pct_mal > 0).sum())}; similitud mínima {res.sim.min():.2f}")
    print(res[(res.pct_mal > 0) | res.pct_mal.isna()].to_string(index=False))
    for g, a, sk in sorted(touched):
        r = res[(res.genotype == g) & (res.animal == a) & (res.session == sk)]
        print(f"  {g} {a} {sk}: {r.pct_mal.iloc[0]:.1f}% mal, similitud {r.sim.iloc[0]:.2f}")


if __name__ == "__main__":
    main()
