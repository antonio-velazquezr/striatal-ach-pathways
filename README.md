# Pathway-resolved striatal acetylcholine

Analysis code for:

> Velazquez-Ruiz JA, Alatriste-León H, Gomez-Perez DL, Avila-Diaz EM, Ramírez-Jarquín JO, Tecuapetla F.
> *Pathway-resolved striatal acetylcholine is selectively engaged by, and required for, updating to positive
> contingencies.* (submitted).

Instituto de Fisiología Celular, Universidad Nacional Autónoma de México.

## What the study does

- **Fiber photometry** of the GRAB-ACh4.3 sensor expressed in a Cre-dependent manner in direct-pathway (D1-Cre) or
  indirect-pathway (A2a-Cre) neurons of the dorsal striatum; 470 nm (ACh) and 410 nm (isosbestic), 15 Hz.
- **Task**: head-fixed Pavlovian conditioning with four tones (CS, 1 s) followed 2 s after CS onset by a large reward
  (5 µl), a small reward (3 µl), no reinforcer or an air puff; 8 acquisition sessions, then all four contingencies
  reversed for 8 update sessions (photometry on update sessions 1, 2, 3, 4, 6 and 8).
- **Optogenetics**: inhibition of striatal cholinergic interneurons (ChAT-Cre; stGtACR2 or Arch3.0 vs eYFP) during
  reversal.

## Repository layout

```
src/ach/        Python package: paths, readers, tone-label audit, plotting and statistics helpers
scripts/        data correction, statistics and figure panels
notebooks/      one notebook per figure (outputs stripped; run them to regenerate panels)
environment.yml conda environment
pyproject.toml  installs src/ach as an editable package
```

Main entry points:

| Step | Code |
|---|---|
| Raw files → processed data | `notebooks/00_Preprocesamiento.ipynb` |
| Correct tone labels in 8 reversal sessions and remove two duplicated session files | `scripts/make_corrected_data.py` (audit: `scripts/audit_trial_labels.py`) |
| Figure 1 (behavior), Figure 2 (acquisition signal), Figure S1–S2 | `notebooks/Fig1_Adquisicion.ipynb`, `scripts/fig2CE_points.py`, `scripts/fig2D_panel.py`, `scripts/build_supplementary.py` |
| Figures 3–4 (reversal, A2a and D1) | `notebooks/Fig2_A2a_Reversa.ipynb`, `notebooks/Fig3_D1_Reversa.ipynb`, `scripts/fig34D_panel.py` |
| Figure 5 (optogenetics) | `notebooks/Fig4_Optogenetica.ipynb` |
| Figure S3 (genotypes across reversal) | `notebooks/FigS_Reversa_Genotipos.ipynb`, `scripts/build_supplementary.py` |
| Statistics reported in the paper | `scripts/stats_original.py` (writes `results/data_checks/orig_*.csv`) |
| Figure assembly | `scripts/build_figs_v5.py` (needs the task schematics, not included) |

Notebook and script names follow the numbering of an earlier draft (e.g. `Fig2_A2a_Reversa` builds the A2a reversal
figure, Figure 3 in the manuscript). Comments in the code are in Spanish. Some files and notebook cells also contain
exploratory or alternative analyses that are not reported in the manuscript; the reported statistics are the ones
listed in the table above.

## Installation

```
conda env create -f environment.yml
conda activate acetylcholine
python -m ipykernel install --user --name acetylcholine --display-name "Python (acetylcholine)"
```

## Data

Data are **not** included in this repository. The code expects the following layout at the repository root
(see `data/README.md`):

```
data/raw/behavior/      Arduino lick/tone logs (.txt)
data/raw/photometry/    one folder per RWD photometry session
data/raw/opto/          optogenetic experiments (.mat)
data/processed/         Data.pkl and Data_corregido.pkl
```

Requests for data should be addressed to the corresponding author (Fatuel Tecuapetla, Instituto de Fisiología
Celular, UNAM).

## License

MIT (see `LICENSE`).
