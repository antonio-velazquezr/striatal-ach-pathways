"""Pruebas de rangos estratificadas por animal sobre ensayos individuales (Cochran–Mantel–Haenszel con puntajes de rango).

Dentro de cada animal (estrato) los ensayos se ordenan por rangos (puntajes ridit modificados, rango / (N_h + 1)), de modo
que el nivel de cada animal desaparece y sólo cuentan las diferencias dentro de animal. Se suman entre animales:
  * mean_score(): ¿difieren los grupos (k ≥ 2)? Estadístico de medias de puntajes por fila, χ² con k − 1 gl.
    Con k = 2 es la prueba de van Elteren (Wilcoxon estratificado).
  * correlation(): ¿cambia la señal monótonamente con una covariable ordenada (valor, volumen)? χ² con 1 gl.
Inferencia condicionada a los animales registrados (como un modelo con el animal como factor fijo).
"""
import numpy as np
from scipy.stats import chi2, rankdata


def _scores(y):
    return rankdata(y) / (len(y) + 1)


def mean_score(y, group, stratum):
    """y, group, stratum: arreglos 1D. Devuelve (χ², gl, p)."""
    y, group, stratum = map(np.asarray, (y, group, stratum))
    ok = ~np.isnan(y.astype(float))
    y, group, stratum = y[ok].astype(float), group[ok], stratum[ok]
    levels = np.unique(group)
    k = len(levels)
    d, V = np.zeros(k), np.zeros((k, k))
    for h in np.unique(stratum):
        m = stratum == h
        N = m.sum()
        if N < 2:
            continue
        a = _scores(y[m])
        s2 = ((a - a.mean()) ** 2).mean()
        n = np.array([(group[m] == g).sum() for g in levels], float)
        S = np.array([a[group[m] == g].sum() for g in levels])
        d += S - n * a.mean()
        V += N / (N - 1) * s2 * (np.diag(n) - np.outer(n, n) / N)
    d, V = d[:-1], V[:-1, :-1]
    keep = np.diag(V) > 0
    d, V = d[keep], V[np.ix_(keep, keep)]
    if not len(d):
        return np.nan, 0, np.nan
    Q = float(d @ np.linalg.pinv(V) @ d)
    df = np.linalg.matrix_rank(V)
    return Q, df, chi2.sf(Q, df)


def correlation(y, x, stratum):
    """Correlación de rangos estratificada entre y y una covariable ordenada x. Devuelve (χ², signo, p)."""
    y, x, stratum = (np.asarray(v, float) for v in (y, x, stratum))
    ok = ~np.isnan(y)
    y, x, stratum = y[ok], x[ok], stratum[ok]
    T = E = Vt = 0.0
    for h in np.unique(stratum):
        m = stratum == h
        N = m.sum()
        if N < 2:
            continue
        a, b = _scores(y[m]), x[m]
        T += (a * b).sum()
        E += N * a.mean() * b.mean()
        Vt += ((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum() / (N - 1)
    if Vt <= 0:
        return np.nan, 0, np.nan
    Q = (T - E) ** 2 / Vt
    return Q, np.sign(T - E), chi2.sf(Q, 1)
