"""Rehace los paneles de barras por sesión de las Figuras 3D (A2a) y 4D (D1) de la versión de 5 figuras
(= panel E de las libretas Fig2/Fig3: results/figures/fig2|fig3/panel_E_envio.png) con el estilo nuevo de
ach.fig_reversa.plot_e. Estadística del código original (ach.reversal_panels.panel_e_stats: LMM, razón de verosimilitud, Wald)."""
import warnings

import matplotlib
matplotlib.use("Agg")

from ach import fig_reversa as fr
from ach import reversal_panels as rp
from ach.io import load_data_pkl
import pandas as pd

from ach.paths import DATA_CORRECTED_PKL, FIGURES_DIR

AN = {"A2a": ['8068', '8912', '8914', '8915', '8619', '8620'], "D1": ['9475', '9482', '9024', '9025', '9027', '8641']}
DIRS = {"A2a": "fig2", "D1": "fig3"}

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    C = pd.read_csv(FIGURES_DIR.parent / "data_checks" / "orig_34C.csv")       # scripts/stats_original.py
    for g, an in AN.items():
        sig = {st: x.sort_values("t").marca.to_numpy(bool) for st, x in C[C.genotipo == g].groupby("stim")}
        fr.plot_d(Data, g, an, str(FIGURES_DIR / DIRS[g] / "panel_D_envio.png"), sig=sig)
        stats, tabla = rp.panel_e_stats(Data, g, an)
        tabla.to_csv(FIGURES_DIR.parent / "data_checks" / f"orig_34D_{g}.csv", index=False)
        fr.plot_e(stats, g, str(FIGURES_DIR / DIRS[g] / "panel_E_envio.png"))
        print(g); print(tabla.round(4).to_string(index=False))
