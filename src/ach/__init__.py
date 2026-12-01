"""Utilidades compartidas del proyecto Acetylcholine (rutas y lectura de datos)."""
from .paths import ROOT, DATA_DIR, BEHAVIOR_DIR, PHOTOMETRY_DIR, OPTO_DIR, DATA_PKL, FIGURES_DIR
from .io import parse_name, read_behavior, read_photometry_session, load_data_pkl, load_mat
