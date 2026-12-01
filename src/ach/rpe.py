"""RPE de Rescorla–Wagner (regla delta de una tasa) para el panel F de la Figura 3.

V es el valor esperado de cada tono antes del resultado; se actualiza ensayo por ensayo a lo largo de toda la secuencia
(adquisición + reversa): V ← V + α (r − V), con r = valor ordinal del resultado (Big 2, Small 1, None 0, Puff −1) y V0 = 0.
α es la de cada animal en `results/latent_cause/model_comparison.csv` (modelo "RW", ajustado a las lamidas anticipatorias
por sesión × tono, centradas por sesión; validación cruzada dejando una sesión fuera). RPE = r − V.
Se eligió RW de una tasa en lugar del Go/NoGo de dos tasas porque describe la conducta igual o mejor (BIC menor en ambos
genotipos) con un parámetro menos; la elección no usó la señal de ACh.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = [1, 2, 3, 4, 6, 8]
STIM_OF_TONE = {"Puff → Big": "Stim4", "None → Small": "Stim3", "Small → None": "Stim2", "Big → Puff": "Stim1"}


def rw_values():
    """V antes del US con RW de una tasa, por ensayo, para todos los animales (columnas genotype, animal, t, V_rw)."""
    from .latent_cause import US_VALUES
    from .lc_pipeline import OUT, sequences
    from .signal_models import go_nogo_value
    mc = pd.read_csv(OUT / "model_comparison.csv", dtype={"animal": str})
    rows = []
    for (g, a), seq in sequences().items():
        m = mc[(mc.animal == a) & (mc.model == "RW")]
        if m.empty:
            continue
        al = float(m.alpha_plus.iloc[0])
        seq = seq.sort_values("t")
        V = go_nogo_value(seq["cs"].to_numpy(), US_VALUES[seq["us"].to_numpy()], al, al)
        rows.append(pd.DataFrame({"genotype": g, "animal": a, "t": seq["t"].to_numpy(), "V_rw": V}))
    return pd.concat(rows, ignore_index=True)


def animal_session_table(genotype, animals):
    """RPE medio por animal × sesión UP × tono (columnas animal, day, stim, rpe)."""
    from . import tone_glm
    tab = tone_glm.build_table().merge(rw_values(), on=["genotype", "animal", "t"], how="left")
    tab = tab[(tab.genotype == genotype) & tab.animal.isin(animals)]
    tab["rpe"] = tab.r - tab.V_rw
    out = tab.groupby(["animal", "session_num", "tono"], as_index=False).rpe.mean()
    out["stim"] = out.tono.map(STIM_OF_TONE)
    return out.rename(columns={"session_num": "day"})


def session_means(genotype, animals):
    """{stim: (media, EEM)} del RPE por sesión UP (1, 2, 3, 4, 6, 8), entre animales."""
    t = animal_session_table(genotype, animals)
    out = {}
    for stim, u in t.groupby("stim"):
        g = u.groupby("day").rpe
        out[stim] = (g.mean().reindex(DAYS).to_numpy(), (g.std(ddof=0) / np.sqrt(g.size())).reindex(DAYS).to_numpy())
    return out
