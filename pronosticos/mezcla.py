"""Une las lógicas con un promedio ponderado de sus probabilidades (en logaritmos).

Los pesos son fijos y se eligieron con las temporadas 2016-17 a 2023-24. Dejar que se
aprendieran solos cada temporada dio peores resultados que fijarlos."""
import numpy as np

PESOS = {"goles": 0.50, "elo": 0.25, "ml": 0.25}
PESO_CUOTAS = 0.85


def mezclar(ps, w):
    L = sum(wi * np.log(np.clip(p, 1e-6, 1)) for wi, p in zip(w, ps))
    E = np.exp(L - L.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


def pronostico(P):
    """Nuestro pronóstico: goles + Elo + machine learning, sin mirar las cuotas."""
    return mezclar([P[n] for n in PESOS], PESOS.values())


def con_cuotas(p, q):
    return mezclar([p, q], [1 - PESO_CUOTAS, PESO_CUOTAS])


def ajustar_matriz(M, p):
    """Reescala la matriz de marcadores para que su 1X2 coincida con la mezcla final.
    Así goles, marcador probable y ganador nunca se contradicen."""
    signo = np.sign(np.subtract.outer(np.arange(M.shape[1]), np.arange(M.shape[2])))
    R = M.copy()
    for col, s in enumerate((1, 0, -1)):
        zona = signo == s
        R[:, zona] *= (p[:, col] / M[:, zona].sum(1))[:, None]
    return R


def mercados(R):
    g = np.add.outer(np.arange(R.shape[1]), np.arange(R.shape[2]))
    return R[:, g >= 3].sum(1), R[:, 1:, 1:].sum((1, 2))
