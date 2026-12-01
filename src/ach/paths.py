"""Rutas del proyecto (sustituyen a /content/drive/MyDrive/... de Colab).

Uso en una libreta:
    from ach.paths import BEHAVIOR_DIR, PHOTOMETRY_DIR, FIGURES_DIR
"""
from pathlib import Path


def _find_root(start: Path) -> Path:
    """Sube directorios hasta encontrar environment.yml (raíz del proyecto)."""
    for p in [start, *start.parents]:
        if (p / "environment.yml").exists() and (p / "data").is_dir():
            return p
    raise FileNotFoundError(
        "No encontré la raíz del proyecto (carpeta con environment.yml y data/)."
    )


ROOT = _find_root(Path(__file__).resolve().parent)

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BEHAVIOR_DIR = RAW_DIR / "behavior"          # *.txt del sistema Arduino (lamidas/tonos)
PHOTOMETRY_DIR = RAW_DIR / "photometry"      # una carpeta por sesión RWD
OPTO_DIR = RAW_DIR / "opto"                  # .mat de los experimentos optogenéticos
PROCESSED_DIR = DATA_DIR / "processed"
DATA_PKL = PROCESSED_DIR / "Data.pkl"        # datos procesados exportados desde Colab
DATA_CORRECTED_PKL = PROCESSED_DIR / "Data_corregido.pkl"   # Data.pkl con etiquetas de tono corregidas (scripts/make_corrected_data.py)
ANALYSIS_PKL = DATA_CORRECTED_PKL            # datos que usan los análisis de modelos (libretas 02 y 03)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = ROOT / "docs"
