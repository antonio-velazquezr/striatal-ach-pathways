# Data (not included)

Place the data here with this layout; `src/ach/paths.py` locates the project root by finding this `data/` folder
next to `environment.yml`.

```
data/
├── raw/
│   ├── behavior/      <animal>_<genotype>_<phase>_<session>_<time>.txt   (Arduino; 1 = lick, 11–14 = tones Stim1–4)
│   ├── photometry/    <animal>_<genotype>_<phase>_<session>_<date>/      (RWD: Fluorescence.csv, Events.csv)
│   └── opto/          *.mat
└── processed/
    ├── Data.pkl              processed data (NumPy 2.x pickle)
    └── Data_corregido.pkl    Data.pkl with corrected tone labels and without two
                              duplicated session files (scripts/make_corrected_data.py)
```

Phases: `AQ` acquisition, `UP` update (reversal).
