"""Modelo de causas latentes con prior de proceso de restaurante chino (CRP).

Cada ensayo t es una observación (cs_t, us_t). Se asume que la genera una causa
latente z_t con prior CRP:

    P(z_t = k   | z_1..t-1) = n_k / (t - 1 + alpha)      (causa existente)
    P(z_t = new | z_1..t-1) = alpha / (t - 1 + alpha)    (causa nueva)

Cada causa k tiene sus propias contingencias, con verosimilitud Dirichlet-categórica
colapsada:

    p(cs | k)     = (N_k[cs] + beta_cs) / (n_k + 4 beta_cs)
    p(us | cs, k) = (N_k[cs, us] + beta) / (N_k[cs] + 4 beta)

CRP dependiente de la distancia (ddCRP, Blei & Frazier 2011): opcionalmente, n_k en
el prior se sustituye por una suma de ensayos pasados con decaimiento exponencial de
vida media `half_life` (en ensayos), como el kernel temporal de Gershman et al. 2013.
Con half_life=None es el CRP clásico. Hace falta porque con ~1300 ensayos de
adquisición el CRP clásico da P(nueva) ≈ alpha/1300 y no detecta la reversa.

La inferencia secuencial es un filtro de partículas (Gershman, Blei & Niv 2010,
Psychol Rev; Gershman et al. 2015). Por ensayo devuelve:

    p_new  P(z_t es una causa nueva | cs_1..t, us_1..t)   ← "probabilidad de crear
           un nuevo estado latente", evaluada al observar el US del ensayo t
    value  valor esperado del US dado el CS, antes de observar el US (predice la
           lamida anticipatoria)
    n_causes  número esperado de causas activas
"""
from __future__ import annotations

import numpy as np

N_CS = 4
N_US = 4
# Índices de US: 0 = recompensa grande, 1 = pequeña, 2 = nada, 3 = soplo de aire
US_NAMES = ["big", "small", "none", "puff"]
US_VALUES = np.array([2.0, 1.0, 0.0, -1.0])   # mismo orden ordinal que STIM_VALUES

# Mapeo tono -> US (verificado con lamidas consumatorias en Data.pkl).
# Las llaves 'Stim1'..'Stim4' son la identidad del tono, igual en AQ y UP.
CS_INDEX = {"Stim1": 0, "Stim2": 1, "Stim3": 2, "Stim4": 3}
US_OF_CS = {
    "AQ": np.array([0, 1, 2, 3]),   # Stim1→grande, Stim2→pequeña, Stim3→nada, Stim4→soplo
    "UP": np.array([3, 2, 1, 0]),   # Stim1→soplo,  Stim2→nada,    Stim3→pequeña, Stim4→grande
}


def run_particle_filter(cs, us, alpha, beta, *, half_life=None, beta_cs=1.0,
                        n_particles=500, k_max=50, recycle_tol=1e-2, seed=0, values=US_VALUES):
    """Filtro de partículas para el modelo CRP de causas latentes.

    cs, us    : arrays de enteros (n_trials,) con índices 0..3.
    alpha     : concentración del CRP (tendencia a abrir causas nuevas).
    beta      : fuerza del prior Dirichlet de US|CS (alto = aprende más lento).
    half_life : vida media (ensayos) del peso de ensayos pasados en el prior;
                None = CRP clásico.
    k_max     : nº máximo de causas por partícula. Si una partícula lo alcanza, se
                recicla la causa cuyo peso en el prior es < recycle_tol·alpha (con
                decaimiento, el prior ya no la elegiría en la práctica). Si no hay
                ninguna reciclable, esa partícula no puede abrir causas nuevas.
    Devuelve dict con arrays (n_trials,): 'p_new', 'value', 'n_causes' (causas
    con ensayos asignados) y 'saturated' (fracción de partículas sin poder abrir).
    """
    cs = np.asarray(cs, dtype=int)
    us = np.asarray(us, dtype=int)
    T, P, K = len(cs), int(n_particles), int(k_max)
    rng = np.random.default_rng(seed)
    decay = 1.0 if half_life is None else 2.0 ** (-1.0 / half_life)

    s = np.zeros((P, K))                    # pesos del prior (conteos con decaimiento)
    n = np.zeros((P, K))                    # ensayos asignados a cada causa
    n_cs = np.zeros((P, K, N_CS))           # conteos de CS por causa
    n_us = np.zeros((P, K, N_CS, N_US))     # conteos CS→US por causa
    k_used = np.zeros(P, dtype=int)         # causas activas por partícula
    w = np.full(P, 1.0 / P)                 # pesos normalizados
    cols = np.arange(K)
    rows = np.arange(P)

    p_new = np.empty(T)
    value = np.empty(T)
    n_causes = np.empty(T)
    saturated = np.empty(T)
    us_entropy = np.empty(T)                # entropía de P(US | CS) antes del US, de 0 a 1

    for t in range(T):
        c, u = cs[t], us[t]
        can_open = k_used < K
        new_col = np.minimum(k_used, K - 1)
        # Partículas llenas: reciclar la causa con peso de prior despreciable
        full = np.flatnonzero(~can_open)
        if full.size:
            j = np.argmin(s[full], axis=1)
            ok = s[full, j] < recycle_tol * alpha
            r_rows, r_cols = full[ok], j[ok]
            s[r_rows, r_cols] = 0
            n[r_rows, r_cols] = 0
            n_cs[r_rows, r_cols] = 0
            n_us[r_rows, r_cols] = 0
            new_col[r_rows] = r_cols
            can_open[r_rows] = True
        saturated[t] = np.dot(w, ~can_open)
        # Prior CRP: peso de cada causa existente, alpha en la columna libre/reciclada
        prior = s.copy()
        prior[rows[can_open], new_col[can_open]] = alpha
        prior /= prior.sum(axis=1, keepdims=True)

        lik_cs = (n_cs[:, :, c] + beta_cs) / (n + N_CS * beta_cs)
        cnt = n_us[:, :, c, :]
        p_us = (cnt + beta) / (cnt.sum(axis=2, keepdims=True) + N_US * beta)   # (P,K,4)

        # Predicción antes del US: P(k | cs) y valor esperado
        pk_cs = prior * lik_cs
        pk_cs /= pk_cs.sum(axis=1, keepdims=True)
        v_p = np.einsum("pk,pku,u->p", pk_cs, p_us, values)
        value[t] = np.dot(w, v_p)
        pred_us = w @ np.einsum("pk,pku->pu", pk_cs, p_us)
        us_entropy[t] = -np.sum(pred_us * np.log(np.clip(pred_us, 1e-12, 1))) / np.log(N_US)

        # Posterior tras observar (cs, us)
        joint = prior * lik_cs * p_us[:, :, u]
        marg = joint.sum(axis=1)
        post = joint / marg[:, None]
        pn = np.where(can_open, post[rows, new_col], 0.0)

        w = w * marg
        w /= w.sum()
        p_new[t] = np.dot(w, pn)

        # Muestrear asignación z_t en cada partícula y actualizar conteos
        cdf = np.cumsum(post, axis=1)
        z = (cdf < rng.random(P)[:, None]).sum(axis=1)
        z = np.minimum(z, np.where(k_used < K, k_used, K - 1))  # protege contra redondeo
        s *= decay
        s[rows, z] += 1
        n[rows, z] += 1
        n_cs[rows, z, c] += 1
        n_us[rows, z, c, u] += 1
        k_used = np.maximum(k_used, z + 1)
        n_causes[t] = np.dot(w, (n > 0).sum(axis=1))

        # Remuestreo sistemático si el tamaño efectivo de muestra cae
        if 1.0 / np.sum(w ** 2) < P / 2:
            pos = (rng.random() + np.arange(P)) / P
            idx = np.minimum(np.searchsorted(np.cumsum(w), pos), P - 1)
            s, n, n_cs, n_us, k_used = s[idx], n[idx], n_cs[idx], n_us[idx], k_used[idx]
            w = np.full(P, 1.0 / P)

    return {"p_new": p_new, "value": value, "n_causes": n_causes, "saturated": saturated,
            "us_entropy": us_entropy}


STIMS = ["Stim1", "Stim2", "Stim3", "Stim4"]
TIME_VEC = np.linspace(-2.0, 4.0, 90)          # igual que la libreta principal (15 Hz, -2..4 s)
BASELINE_MASK = (TIME_VEC >= -2.0) & (TIME_VEC < -1.5)
CS_MASK = (TIME_VEC >= 0.0) & (TIME_VEC <= 2.0)
US_MASK = (TIME_VEC >= 2.0) & (TIME_VEC <= 4.0)


def _window_means(trace):
    """z-score respecto a la línea base (-2 a -1.5 s) y media en ventanas CS y US,
    igual que `baseline_zscore` + CS_MASK/US_MASK de la libreta principal."""
    mu, sd = np.nanmean(trace[BASELINE_MASK]), np.nanstd(trace[BASELINE_MASK])
    z = (trace - mu) / sd if sd > 0 else trace - mu
    return np.nanmean(z[CS_MASK]), np.nanmean(z[US_MASK])


def _session_sort_key(key):
    phase, num = key.split("_")
    return ({"AQ": 0, "UP": 1}[phase], int(num))


# Sesiones de Data.pkl que son copia exacta de otra (conducta y fotometría idénticas,
# misma carpeta de fecha 2025_05_05; ver DATA_NOTES.md). Se tratan como faltantes.
DUPLICATE_SESSIONS = frozenset({("8912", "AQ_7"), ("8915", "AQ_7")})


def build_sequence(Data, genotype, animal, *, seed=0, trials_per_cs=40,
                   exclude=DUPLICATE_SESSIONS):
    """Secuencia ensayo a ensayo de un animal (AQ_1 … UP_último) como DataFrame.

    Columnas: session, phase, session_num, trial, t (índice global), cs, us,
    observed (orden real del archivo de conducta), lick_ant (lamidas anticipatorias),
    auc_cs_470, auc_us_470, auc_cs_410, auc_us_410 (NaN si no hay fotometría alineada).

    Sesiones sin archivo de conducta se rellenan con un orden aleatorio de 40 ensayos
    por tono con las contingencias de su fase (observed=False). Sesiones con fotometría
    cuyo nº de ensayos alineados no coincide con stimulus_order se dejan sin AUC, porque
    no se puede saber qué ensayo se perdió. Las sesiones (animal, sesión) en `exclude`
    se tratan como faltantes (por defecto, los duplicados de DUPLICATE_SESSIONS).
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    sessions = Data[genotype][animal]
    keys = [k for k in sessions if k.split("_")[0] in ("AQ", "UP")]
    rows = []
    for phase in ("AQ", "UP"):
        nums = [int(k.split("_")[1]) for k in keys if k.startswith(phase)]
        for num in range(1, max(nums) + 1 if nums else 1):
            key = f"{phase}_{num}"
            sess = {} if (animal, key) in exclude else sessions.get(key, {})
            order = sess.get("stimulus_order")
            observed = order is not None and len(order) > 0
            if observed:
                cs = np.asarray(order, dtype=int) - 11          # códigos 11..14 -> 0..3
            else:
                cs = rng.permutation(np.repeat(np.arange(N_CS), trials_per_cs))
            us = US_OF_CS[phase][cs]

            # lamidas anticipatorias por ensayo: matriz (tono, ocurrencia)
            beh = sess.get("behavioral_analysis") if observed else None
            occ = np.zeros(N_CS, dtype=int)
            occurrence = np.empty(len(cs), dtype=int)
            for i, c in enumerate(cs):
                occurrence[i] = occ[c]
                occ[c] += 1
            lick = np.full(len(cs), np.nan)
            if beh is not None:
                ant = beh["anticipatory_matrix"]
                ok = occurrence < ant.shape[1]
                lick[ok] = ant[cs[ok], occurrence[ok]]

            # AUC por ensayo (sólo si el alineamiento es 1 a 1 con stimulus_order)
            auc = np.full((len(cs), 4), np.nan)
            a470, a410 = sess.get("aligned_470"), sess.get("aligned_410")
            occ_map = sess.get("aligned_occurrence")   # sólo en Data_corregido.pkl, sesiones corregidas
            if observed and a470 is not None and occ_map is not None:
                where = {(s, int(o)): k for s in STIMS for k, o in enumerate(occ_map.get(s, []))}
                for i, (c, j) in enumerate(zip(cs, occurrence)):
                    k = where.get((STIMS[c], int(j)))
                    if k is not None:
                        auc[i, :2] = _window_means(a470[STIMS[c]][k])
                        auc[i, 2:] = _window_means(a410[STIMS[c]][k])
            elif observed and a470 is not None:
                n_al = sum(len(a470.get(s, [])) for s in STIMS)
                if n_al == len(cs):
                    for i, (c, j) in enumerate(zip(cs, occurrence)):
                        auc[i, :2] = _window_means(a470[STIMS[c]][j])
                        auc[i, 2:] = _window_means(a410[STIMS[c]][j])

            for i in range(len(cs)):
                rows.append((key, phase, num, i, cs[i], us[i], observed, lick[i], *auc[i]))

    df = pd.DataFrame(rows, columns=["session", "phase", "session_num", "trial", "cs", "us",
                                     "observed", "lick_ant", "auc_cs_470", "auc_us_470",
                                     "auc_cs_410", "auc_us_410"])
    df.insert(0, "t", np.arange(len(df)))
    df.insert(0, "animal", animal)
    df.insert(0, "genotype", genotype)
    return df


def _linear_r2(y, v):
    """R² de y ~ a + b·v por mínimos cuadrados; -inf si b <= 0 (el valor debe
    predecir más lamidas, no menos). Devuelve (b, R²)."""
    X = np.column_stack([np.ones(len(v)), v])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - (y - X @ coef).var() / y.var()
    return coef[1], (r2 if coef[1] > 0 else -np.inf)


def fit_to_licks(seq, grid, *, objective="trial", n_particles=200, seed=0, max_saturation=0.01):
    """Ajuste por rejilla de (alpha, beta, half_life) a las lamidas anticipatorias.

    Para cada combinación se calculan dos R² con el mismo valor predicho:
      r2_trial   : lamidas ~ a + b·valor, ensayo a ensayo (muy ruidoso);
      r2_session : medias sesión × tono centradas por sesión, es decir
                   lamidas ~ efecto_fijo_sesión + b·valor sobre las medias. El nivel
                   global de lamidas cambia mucho de un día a otro (motivación) y el
                   modelo no lo predice; lo que sí predice es la diferencia entre tonos.
    `objective` ('trial' o 'session') decide cuál se maximiza.
    Las combinaciones en las que alguna vez más de `max_saturation` de las partículas
    llegan a k_max sin poder abrir una causa nueva quedan descartadas (R² = -inf),
    porque ahí P(nuevo estado) está forzada a 0 por el límite y no por el modelo.
    Devuelve (mejor_dict, tabla_de_rejilla)."""
    import pandas as pd

    if objective not in ("trial", "session"):
        raise ValueError("objective debe ser 'trial' o 'session'")
    cs, us = seq["cs"].to_numpy(), seq["us"].to_numpy()
    y = seq["lick_ant"].to_numpy()
    ok = ~np.isnan(y)
    # celda sesión × tono de cada ensayo con conducta, y sesión de cada celda
    sess = seq["session"].to_numpy()[ok].astype(str)
    cell = pd.factorize(np.char.add(np.char.add(sess, "_"), cs[ok].astype(str)))[0]
    n_cell = np.bincount(cell)
    cell_sess = pd.factorize(sess[np.unique(cell, return_index=True)[1]])[0]

    def centered_cell_means(x):
        m = np.bincount(cell, x) / n_cell
        return m - (np.bincount(cell_sess, m) / np.bincount(cell_sess))[cell_sess]

    y_cell = centered_cell_means(y[ok])
    out = []
    for alpha, beta, h in grid:
        res = run_particle_filter(cs, us, alpha, beta, half_life=h,
                                  n_particles=n_particles, seed=seed)
        v, sat = res["value"][ok], res["saturated"].max()
        b_t, r2_t = _linear_r2(y[ok], v)
        b_s, r2_s = _linear_r2(y_cell, centered_cell_means(v))
        if sat > max_saturation:
            r2_t = r2_s = -np.inf
        out.append({"alpha": alpha, "beta": beta, "half_life": h, "saturation": sat,
                    "slope_trial": b_t, "r2_trial": r2_t,
                    "slope_session": b_s, "r2_session": r2_s})
    tab = pd.DataFrame(out)
    return tab.loc[tab[f"r2_{objective}"].idxmax()].to_dict(), tab


def run_final_model(seq, alpha, beta, half_life=None, *, n_particles=2000, seeds=(0, 1, 2)):
    """Corre el filtro con parámetros fijos y varias semillas; devuelve una copia de
    `seq` con p_new, value, n_causes y saturated promediados entre semillas."""
    h = None if half_life is None or np.isnan(half_life) else float(half_life)
    res = [run_particle_filter(seq["cs"], seq["us"], alpha, beta, half_life=h,
                               n_particles=n_particles, seed=s) for s in seeds]
    out = seq.copy()
    for key in ("p_new", "value", "n_causes", "saturated"):
        out[key] = np.mean([r[key] for r in res], axis=0)
    return out


def simulate_task(n_aq=8, n_up=8, trials_per_cs=40, seed=0):
    """Secuencia ideal de la tarea (orden aleatorio por sesión). Útil para validar."""
    rng = np.random.default_rng(seed)
    cs, us, phase, sess = [], [], [], []
    for ph, n_s in (("AQ", n_aq), ("UP", n_up)):
        for s in range(1, n_s + 1):
            order = rng.permutation(np.repeat(np.arange(N_CS), trials_per_cs))
            cs.extend(order)
            us.extend(US_OF_CS[ph][order])
            phase.extend([ph] * len(order))
            sess.extend([s] * len(order))
    return np.array(cs), np.array(us), np.array(phase), np.array(sess)
