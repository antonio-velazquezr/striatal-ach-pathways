"""¿Qué variable del aprendizaje explica la señal de ACh en cada genotipo?

Regresores por ensayo:
  r         valor del US entregado (grande 2, pequeña 1, nada 0, soplo -1)
  V         valor esperado antes del US (CRP promediado sobre la posterior de θ, o Go/NoGo)
  rpe       error de predicción con signo, r - V
  abs_rpe   sorpresa sin signo, |r - V|
  pos_rpe   sólo la parte positiva del RPE
  log_pnew  log10 P(nuevo estado), promediada sobre la posterior de θ del CRP

Todo se centra dentro de animal × sesión, para comparar ensayos y tonos de una misma sesión y
quitar derivas lentas de la señal. La inferencia se hace entre animales: un coeficiente por animal
y prueba t sobre esos coeficientes (n = 6 por genotipo), porque los ensayos de un animal no son
independientes. La comparación de modelos usa validación cruzada dejando un animal fuera.

La prueba clave es `AUC ~ r + V` (Bayer & Glimcher 2005): un RPE predice coeficientes de signo
opuesto para r y V, porque RPE = r - V.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .io import load_data_pkl
from .latent_cause import DUPLICATE_SESSIONS, US_VALUES, run_final_model
from .lc_pipeline import ANIMALS, OUT, sequences
from .paths import ANALYSIS_PKL

POSTERIOR_MASS = 0.95
N_PARTICLES = 500
SEEDS = (0, 1, 2)
REGRESSORS_FILE = "signal_regressors.csv"

SINGLE_MODELS = {"Resultado (r)": ["r"], "Valor (V)": ["V"], "RPE (r − V)": ["rpe"],
                 "Sorpresa |RPE|": ["abs_rpe"], "RPE positivo": ["pos_rpe"],
                 "P(nuevo estado)": ["log_pnew"]}
ALL_MODELS = {**SINGLE_MODELS, "r + V": ["r", "V"]}
LICKS = ["lick_cons", "lick_ant"]

_DATA = None


def _data():
    global _DATA
    if _DATA is None:
        _DATA = load_data_pkl(ANALYSIS_PKL)
    return _DATA


def consummatory_licks(seq, genotype, animal):
    """Lamidas consumatorias (2-4 s) por ensayo, con el mismo índice de ocurrencia que lick_ant."""
    sessions = _data()[genotype][animal]
    cs = seq["cs"].to_numpy()
    occurrence = seq.groupby(["session", "cs"]).cumcount().to_numpy()
    out = np.full(len(seq), np.nan)
    for session, idx in seq.groupby("session").indices.items():
        if (animal, session) in DUPLICATE_SESSIONS or not seq["observed"].iloc[idx[0]]:
            continue
        ba = sessions.get(session, {}).get("behavioral_analysis")
        if ba is None:
            continue
        mat = ba["consumatory_matrix"]
        ok = occurrence[idx] < mat.shape[1]
        out[idx[ok]] = mat[cs[idx[ok]], occurrence[idx[ok]]]
    return out


def go_nogo_value(cs, r, alpha_plus, alpha_minus):
    """Valor antes del US con el Go/NoGo de dos tasas de la libreta principal."""
    V, out = np.zeros(4), np.empty(len(cs))
    for t, (c, l) in enumerate(zip(cs, r)):
        out[t] = V[c]
        delta = l - V[c]
        V[c] += (alpha_plus if delta > 0 else alpha_minus) * delta
    return out


def build_regressors(key, mass=POSTERIOR_MASS, n_particles=N_PARTICLES, seeds=SEEDS, out=OUT):
    genotype, animal = key
    seq = sequences()[key].copy()
    seq["r"] = US_VALUES[seq["us"].to_numpy()]
    seq["occurrence"] = seq.groupby(["session", "cs"]).cumcount()
    seq["lick_cons"] = consummatory_licks(seq, genotype, animal)

    post = pd.read_csv(out / "crp_bayes_posterior.csv", dtype={"animal": str})
    post = post[post["animal"] == animal].sort_values("post", ascending=False)
    post = post[post["post"].cumsum().shift(fill_value=0) < mass]
    weights = (post["post"] / post["post"].sum()).to_numpy()
    V, p_new = np.zeros(len(seq)), np.zeros(len(seq))
    for w, row in zip(weights, post.itertuples()):
        res = run_final_model(seq, row.alpha, row.beta, row.half_life,
                              n_particles=n_particles, seeds=seeds)
        V += w * res["value"].to_numpy()
        p_new += w * res["p_new"].to_numpy()
    seq["V_crp"], seq["pnew"] = V, p_new
    seq["n_theta"] = len(post)

    mc = pd.read_csv(out / "model_comparison.csv", dtype={"animal": str})
    g = mc[(mc["animal"] == animal) & (mc["model"] == "GoNoGo")].iloc[0]
    seq["V_gng"] = go_nogo_value(seq["cs"].to_numpy(), seq["r"].to_numpy(), g.alpha_plus, g.alpha_minus)
    return seq[seq["auc_us_470"].notna()].reset_index(drop=True)


def run_regressors(out=OUT, max_workers=None):
    max_workers = max_workers or min(len(ANIMALS), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        table = pd.concat(ex.map(build_regressors, ANIMALS), ignore_index=True)
    table.to_csv(out / REGRESSORS_FILE, index=False)
    return table


def add_predictors(df, source="crp"):
    """Agrega los regresores usando V del CRP ('crp') o de Go/NoGo ('gng')."""
    d = df[(df["t"] > 0) & df["lick_ant"].notna() & df["lick_cons"].notna()].copy()
    d["V"] = d[f"V_{source}"]
    d["rpe"] = d["r"] - d["V"]
    d["abs_rpe"] = d["rpe"].abs()
    d["pos_rpe"] = d["rpe"].clip(lower=0)
    d["log_pnew"] = np.log10(d["pnew"].clip(lower=1e-8))
    return d


PREDICTORS = ["r", "V", "rpe", "abs_rpe", "pos_rpe", "log_pnew"]


def _centered(d, y):
    cols = [y, *PREDICTORS, *LICKS]
    out = d[cols] - d.groupby(["animal", "session"])[cols].transform("mean")
    return out


def _zscore(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0


def _ols(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def animal_coefficients(d, y, licks=False):
    """Coeficientes por animal, por DE de cada predictor (la escala de V cambia con β en el CRP)."""
    rows = []
    for (g, a), x in d.groupby(["genotype", "animal"], sort=False):
        c = _centered(x, y)
        nuisance = [_zscore(c[k]).to_numpy() for k in LICKS] if licks else []
        for model, preds in ALL_MODELS.items():
            X = np.column_stack([*[_zscore(c[p]).to_numpy() for p in preds], *nuisance])
            b = _ols(X, c[y].to_numpy())
            for p, v in zip(preds, b):
                rows.append({"genotype": g, "animal": a, "model": model, "term": p, "coef": v})
    return pd.DataFrame(rows)


def group_test(coefs):
    """Prueba t entre animales, con BH entre los modelos simples de cada genotipo."""
    rows = []
    for (g, model, term), x in coefs.groupby(["genotype", "model", "term"], sort=False):
        v = x["coef"].to_numpy()
        ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
        rows.append({"genotype": g, "model": model, "term": term, "n": len(v), "coef": v.mean(),
                     "ci_low": ci[0], "ci_high": ci[1], "p": stats.ttest_1samp(v, 0).pvalue,
                     "same_sign": int(max((v > 0).sum(), (v < 0).sum()))})
    t = pd.DataFrame(rows)
    t["q"] = np.nan
    for g in t["genotype"].unique():
        m = (t["genotype"] == g) & (t["model"] != "r + V")
        t.loc[m, "q"] = multipletests(t.loc[m, "p"], method="fdr_bh")[1]
    return t


def leave_one_animal_out(d, y, licks=True):
    """R² en el animal no visto, y mejora sobre el modelo nulo (sólo lamidas, o nada)."""
    rows = []
    for g, dg in d.groupby("genotype", sort=False):
        parts = {}
        for a, x in dg.groupby("animal", sort=False):
            c = _centered(x, y)
            parts[a] = (pd.DataFrame({k: _zscore(c[k]) for k in [*PREDICTORS, *LICKS]}), c[y].to_numpy())
        for held in parts:
            test_x, test_y = parts[held]
            sst = (test_y ** 2).sum()
            train = [p for a, p in parts.items() if a != held]
            y_tr = np.concatenate([p[1] for p in train])
            base = LICKS if licks else []

            def score(cols):
                if not cols:
                    return 0.0
                X = np.concatenate([p[0][cols].to_numpy() for p in train])
                return 1 - ((test_y - test_x[cols].to_numpy() @ _ols(X, y_tr)) ** 2).sum() / sst

            null = score(base)
            for model, preds in ALL_MODELS.items():
                rows.append({"genotype": g, "animal": held, "model": model,
                             "r2_null": null, "delta_r2": score([*preds, *base]) - null})
    return pd.DataFrame(rows)


def first_trials_up1(df, y="auc_us_470", n=10):
    """Primeras vs últimas n presentaciones de cada tono en UP_1, por animal."""
    d = df[df["session"] == "UP_1"]
    rows = []
    for (g, a, c), x in d.groupby(["genotype", "animal", "cs"], sort=False):
        x = x.sort_values("occurrence")
        rows.append({"genotype": g, "animal": a, "cs": c, "early": x[y].iloc[:n].mean(),
                     "late": x[y].iloc[-n:].mean(), "pnew_early": x["pnew"].iloc[:n].mean(),
                     "pnew_late": x["pnew"].iloc[-n:].mean()})
    t = pd.DataFrame(rows)
    t["diff"] = t["early"] - t["late"]
    return t


def all_group_tests(df, sources=("crp", "gng"), windows=("auc_us_470", "auc_us_410", "auc_cs_470")):
    """Coeficientes por animal y pruebas de grupo para cada fuente de V, ventana y control."""
    coefs, tests = [], []
    for src in sources:
        d = add_predictors(df, src)
        for y in windows:
            for licks in (False, True):
                c = animal_coefficients(d, y, licks=licks).assign(source=src, window=y, licks=licks)
                coefs.append(c)
                tests.append(group_test(c).assign(source=src, window=y, licks=licks))
    return pd.concat(coefs, ignore_index=True), pd.concat(tests, ignore_index=True)


def genotype_difference(coefs):
    """D1 - A2a en cada coeficiente (Welch, n = 6 por grupo)."""
    rows = []
    keys = ["source", "window", "licks", "model", "term"]
    for k, x in coefs.groupby(keys, sort=False):
        a, b = (x.loc[x["genotype"] == g, "coef"].to_numpy() for g in ("A2a", "D1"))
        rows.append({**dict(zip(keys, k)), "A2a": a.mean(), "D1": b.mean(), "diff": b.mean() - a.mean(),
                     "p": stats.ttest_ind(b, a, equal_var=False).pvalue})
    return pd.DataFrame(rows)


def outcome_growth(df, y="auc_us_470", source="crp"):
    """En UP: ¿el efecto del resultado r sobre la señal cambia con los días? AUC ~ r + r × día."""
    d = add_predictors(df, source)
    d = d[d["phase"] == "UP"]
    rows = []
    for (g, a), x in d.groupby(["genotype", "animal"], sort=False):
        c = x[[y, "r"]] - x.groupby("session")[[y, "r"]].transform("mean")
        day = x["session_num"] - x["session_num"].mean()
        X = np.column_stack([_zscore(c["r"]), _zscore(c["r"] * day)])
        b = _ols(X, c[y].to_numpy())
        rows.append({"genotype": g, "animal": a, "n_sessions": x["session"].nunique(),
                     "r": b[0], "r_x_dia": b[1]})
    return pd.DataFrame(rows)


# Tonos que pasan a positivo en la reversa
POSITIVE_TONES = {2: "None→Small", 3: "Puff→Big"}
POSITIVE_PREDICTORS = {"log_pnew": "P(nuevo estado)", "rpe": "RPE (r − V)"}


def positive_tone_data(df, source="crp"):
    """Ensayos de UP de los tonos que pasan a positivo. Dentro de un tono r es fijo: RPE = r − V."""
    d = add_predictors(df, source)
    d = d[(d["phase"] == "UP") & d["cs"].isin(POSITIVE_TONES)].copy()
    d["tone"] = d["cs"].map(POSITIVE_TONES)
    return d


def positive_points(d, pred, y="auc_us_470", level="trial"):
    """Puntos del scatter, con el predictor en DE por animal × tono.

    level='trial':   ensayos, centrados dentro de animal × sesión × tono (variación dentro de sesión).
    level='session': medias de sesión, centradas dentro de animal × tono (cambio entre días).
    """
    cols = [pred, y, *LICKS]
    parts = []
    for (g, a, t), x in d.groupby(["genotype", "animal", "tone"], sort=False):
        if level == "trial":
            c, sessions = x[cols] - x.groupby("session")[cols].transform("mean"), x["session"].to_numpy()
        else:
            m = x.groupby("session")[cols].mean()
            c, sessions = m - m.mean(), m.index.to_numpy()
        parts.append(pd.DataFrame({"genotype": g, "animal": a, "tone": t, "session": sessions,
                                   "x": _zscore(c[pred]).to_numpy(), "y": c[y].to_numpy(),
                                   **{k: _zscore(c[k]).to_numpy() for k in LICKS}}))
    return pd.concat(parts, ignore_index=True)


def positive_slopes(points, licks=False):
    """Pendiente y r de Pearson por animal × tono."""
    rows = []
    for (g, a, t), x in points.groupby(["genotype", "animal", "tone"], sort=False):
        X = x[["x", *LICKS]].to_numpy() if licks else x[["x"]].to_numpy()
        rows.append({"genotype": g, "animal": a, "tone": t, "n_points": len(x),
                     "slope": _ols(X, x["y"].to_numpy())[0], "r": np.corrcoef(x["x"], x["y"])[0, 1]})
    return pd.DataFrame(rows)


def positive_regression(df, sources=("crp", "gng"), windows=("auc_us_470", "auc_us_410"),
                        levels=("trial", "session")):
    """Pendientes por animal y prueba t entre animales; BH entre las 4 pruebas de cada genotipo."""
    all_slopes, rows = [], []
    for src in sources:
        d = positive_tone_data(df, src)
        for y in windows:
            for level in levels:
                # Con 3 sesiones en algunos animales, el control de lamidas sólo es posible por ensayo
                for licks in ((False, True) if level == "trial" else (False,)):
                    key = {"source": src, "window": y, "level": level, "licks": licks}
                    block = []
                    for pred in POSITIVE_PREDICTORS:
                        s = positive_slopes(positive_points(d, pred, y, level), licks).assign(pred=pred, **key)
                        all_slopes.append(s)
                        for (g, t), x in s.groupby(["genotype", "tone"], sort=False):
                            v = x["slope"].to_numpy()
                            other = s[(s["genotype"] != g) & (s["tone"] == t)]["slope"].to_numpy()
                            ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
                            block.append({**key, "pred": pred, "genotype": g, "tone": t, "n": len(v),
                                          "slope": v.mean(), "ci_low": ci[0], "ci_high": ci[1],
                                          "r_mean": x["r"].mean(), "p": stats.ttest_1samp(v, 0).pvalue,
                                          "same_sign": int(max((v > 0).sum(), (v < 0).sum())),
                                          "p_genotype": stats.ttest_ind(v, other, equal_var=False).pvalue})
                    b = pd.DataFrame(block)
                    b["q"] = np.nan
                    for g in b["genotype"].unique():
                        m = b["genotype"] == g
                        b.loc[m, "q"] = multipletests(b.loc[m, "p"], method="fdr_bh")[1]
                    rows.append(b)
    return pd.concat(all_slopes, ignore_index=True), pd.concat(rows, ignore_index=True)
