"""Lectura de los formatos de datos del proyecto.

Convención de nombres (sesiones de conducta y fotometría):
    <animal>_<genotipo>_<fase>_<sesión>_<sufijo>
    p. ej. 8068_A2a_AQ_1_1742.txt          (sufijo = hora de inicio)
           8068_A2a_UP_3_2025_07_06/        (sufijo = fecha)
    fase: AQ = adquisición, UP = actualización (reversa), UR = ver README
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

NAME_RE = re.compile(
    r"^(?P<animal>\d+)_(?P<genotype>A2a|D1)_(?P<phase>[A-Z]+)_(?P<session>\d+)_(?P<suffix>.+)$",
    re.IGNORECASE,
)

TONE_CODES = {11: "Stim1", 12: "Stim2", 13: "Stim3", 14: "Stim4"}
LICK_CODE = 1


def parse_name(name: str) -> dict | None:
    """Extrae animal, genotipo, fase y número de sesión de un nombre de archivo/carpeta."""
    m = NAME_RE.match(Path(name).stem if name.endswith(".txt") else name)
    if not m:
        return None
    d = m.groupdict()
    d["animal"] = int(d["animal"])
    d["session"] = int(d["session"])
    return d


# ── Conducta (Arduino) ─────────────────────────────────────────────────────
def read_behavior(path: str | Path,
                  tone_codes: dict[int, str] = TONE_CODES,
                  lick_code: int = LICK_CODE):
    """Lee un .txt de conducta.

    Formato por línea: "HH:MM:SS.<µs>.<timestamp_ms>.<código>.<x>"; la primera
    línea es encabezado. Devuelve (licks_ms ordenados, [(t_ms, 'StimN'), ...]).
    """
    licks, tones = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        next(f, None)                                   # encabezado
        for line in f:
            p = line.strip().split(".")
            if len(p) < 4:
                continue
            try:
                ts, code = float(p[2]), int(p[3])
            except ValueError:
                continue
            if code == lick_code:
                licks.append(ts)
            elif code in tone_codes:
                tones.append((ts, tone_codes[code]))
    tones.sort()
    return np.sort(np.asarray(licks, dtype=float)), tones


# ── Fotometría (RWD) ───────────────────────────────────────────────────────
def read_fluorescence(path: str | Path) -> pd.DataFrame:
    """Lee Fluorescence.csv (1ª línea = configuración JSON) o
    Fluorescence-unaligned.csv (formato largo: TimeStamp, Lights, Channel1)."""
    path = Path(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline()
    skip = 1 if first.lstrip().startswith("{") else 0
    df = pd.read_csv(path, skiprows=skip)
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def read_photometry_session(folder: str | Path) -> dict:
    """Carga los archivos disponibles de una carpeta de sesión.

    Devuelve dict con claves 'fluorescence', 'fluorescence_unaligned', 'events'
    (None si el archivo no existe) y 'meta' (de parse_name).
    """
    folder = Path(folder)
    out = {"meta": parse_name(folder.name), "folder": folder}
    f = folder / "Fluorescence.csv"
    fu = folder / "Fluorescence-unaligned.csv"
    ev = folder / "Events.csv"
    out["fluorescence"] = read_fluorescence(f) if f.exists() else None
    out["fluorescence_unaligned"] = read_fluorescence(fu) if fu.exists() else None
    out["events"] = pd.read_csv(ev) if ev.exists() else None
    return out


# ── Datos procesados / optogenética ────────────────────────────────────────
def load_data_pkl(path: str | Path | None = None):
    """Carga Data.pkl (requiere NumPy >= 2, con el que se guardó en Colab)."""
    if path is None:
        from .paths import DATA_PKL as path
    with open(path, "rb") as f:
        return pickle.load(f)


def load_mat(path: str | Path) -> dict:
    """Carga un .mat (v5) sin las llaves internas de MATLAB."""
    from scipy.io import loadmat
    d = loadmat(path, squeeze_me=True, struct_as_record=False)
    return {k: v for k, v in d.items() if not k.startswith("__")}
