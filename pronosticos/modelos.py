"""Las lógicas individuales. Todas devuelven probabilidades [local, empate, visita]
y solo usan información anterior al partido que pronostican."""
import warnings
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import penaltyblog as pb
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

VARIABLES = ["elo_dif", "elo_local", "elo_visita", "pts_local", "pts_visita", "gf_local", "gc_local",
             "gf_visita", "gc_visita", "casa_dg", "fuera_dg", "descanso_local", "descanso_visita", "jugados"]
TIROS = ["puerta_dif", "tiros_dif"]


def resultado(t):
    return np.where(t.gl > t.gv, 0, np.where(t.gl == t.gv, 1, 2))


def variables(partidos, k=20, ventaja=65):
    """Recorre los partidos en orden y anota el estado de cada equipo ANTES de jugar:
    Elo, puntos y goles recientes, rendimiento en casa/fuera y días de descanso.
    Las filas sin goles (partidos futuros) se leen pero no actualizan nada."""
    elo = {}
    pts = defaultdict(lambda: deque(maxlen=6))
    gf, gc = defaultdict(lambda: 1.35), defaultdict(lambda: 1.35)
    casa, fuera = defaultdict(float), defaultdict(float)
    pf, pc = defaultdict(lambda: 4.5), defaultdict(lambda: 4.5)
    tf, tc = defaultdict(lambda: 12.5), defaultdict(lambda: 12.5)
    ultimo, jug = {}, defaultdict(int)
    filas = []
    for r in partidos.itertuples():
        a, b = r.local, r.visita
        for e in (a, b):
            elo.setdefault(e, 1600.0 if r.primera else 1450.0)
        d = lambda e: min((r.fecha - ultimo[e]).days, 14) if e in ultimo else 14
        m = lambda e: np.mean(pts[e]) if pts[e] else 1.3
        filas.append((elo[a] - elo[b], elo[a], elo[b], m(a), m(b), gf[a], gc[a], gf[b], gc[b],
                      casa[a], fuera[b], d(a), d(b), min(jug[a, r.temporada], jug[b, r.temporada]),
                      (pf[a] - pc[a]) - (pf[b] - pc[b]), (tf[a] - tc[a]) - (tf[b] - tc[b])))
        if pd.isna(r.gl):
            ultimo[a] = ultimo[b] = r.fecha  # solo cuenta para el descanso del siguiente
            continue
        dif = r.gl - r.gv
        s = 1.0 if dif > 0 else 0.5 if dif == 0 else 0.0
        esp = 1 / (1 + 10 ** (-(elo[a] + ventaja - elo[b]) / 400))
        cambio = k * (1 + np.log(max(abs(dif), 1))) * (s - esp)
        elo[a] += cambio
        elo[b] -= cambio
        pts[a].append(3 if dif > 0 else int(dif == 0))
        pts[b].append(3 if dif < 0 else int(dif == 0))
        for e, x, y in ((a, r.gl, r.gv), (b, r.gv, r.gl)):
            gf[e] += 0.12 * (x - gf[e])
            gc[e] += 0.12 * (y - gc[e])
            ultimo[e] = r.fecha
            jug[e, r.temporada] += 1
        if not pd.isna(r.pl):
            for F, C, x, y in ((pf, pc, r.pl, r.pv), (tf, tc, r.tl, r.tv)):
                F[a] += 0.1 * (x - F[a])
                C[a] += 0.1 * (y - C[a])
                F[b] += 0.1 * (y - F[b])
                C[b] += 0.1 * (x - C[b])
        casa[a] += 0.12 * (dif - casa[a])
        fuera[b] += 0.12 * (-dif - fuera[b])
    return pd.DataFrame(filas, columns=VARIABLES + TIROS, index=partidos.index)


def ajustar_dixon_coles(previos, hoy, xi=0.0025, dias=365 * 4):
    t = previos[previos.fecha >= hoy - pd.Timedelta(days=dias)]
    pesos = np.exp(-xi * (hoy - t.fecha).dt.days.to_numpy(float))
    m = pb.models.DixonColesGoalModel(t.gl.to_numpy(), t.gv.to_numpy(), t.local.to_numpy(),
                                      t.visita.to_numpy(), pesos)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit()
    return m


def dixon_coles(jugados, objetivo, xi=0.0025):
    """Matriz de marcadores 0-0…9-9 por partido, reajustando el modelo en cada semana."""
    N, salida = 10, np.full((len(objetivo), 10, 10), np.nan)
    semanas = objetivo.fecha.dt.to_period("W").dt.start_time
    pos = pd.Series(range(len(objetivo)), index=objetivo.index)
    for _, g in objetivo.groupby(semanas):
        hoy = g.fecha.min()
        previos = jugados[jugados.fecha < hoy]
        m = ajustar_dixon_coles(previos, hoy, xi)
        ventana = previos[previos.fecha >= hoy - pd.Timedelta(days=365 * 4)]
        vistos = set(ventana.local) & set(ventana.visita)
        for i, r in g.iterrows():
            if not {r.local, r.visita} <= vistos:
                continue  # equipo sin historial: queda vacío
            M = np.asarray(m.predict(r.local, r.visita, max_goals=N).grid)[:N, :N]
            salida[pos[i]] = M / M.sum()
    return salida


def matriz_a_1x2(M):
    return np.stack([np.tril(M, -1).sum((1, 2)), np.trace(M, axis1=1, axis2=2),
                     np.triu(M, 1).sum((1, 2))], 1)


def modelo_elo():
    return LogisticRegression(C=1.0, max_iter=1000)


def modelo_xgb():
    return XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.7,
                         colsample_bytree=0.5, min_child_weight=40, reg_lambda=20,
                         objective="multi:softprob", n_jobs=2, random_state=7)


def cuotas(t):
    """Probabilidades que implican las cuotas, quitando el margen de la casa (método de potencia)."""
    from scipy.optimize import brentq
    O = 1 / t[["c1", "cx", "c2"]].to_numpy(float)
    P = np.full_like(O, np.nan)
    for i, o in enumerate(O):
        if np.isfinite(o).all():
            P[i] = o ** brentq(lambda z: (o ** z).sum() - 1, 0.5, 3)
    return P
