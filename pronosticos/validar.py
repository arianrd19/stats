"""Validación hacia adelante: cada mes de 2026 se pronostica solo con partidos anteriores.

Uso: python -m pronosticos.validar [desde]   -> escribe web/validacion.json
Con otra fecha (p. ej. 2003-08-01) solo compara en pantalla, sin tocar la web."""
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import datos, metricas, mezcla, modelos

PRUEBA = pd.Timestamp("2026-01-01")
CALENTAMIENTO = pd.Timedelta(days=60)  # primeras semanas: el Elo aún no distingue equipos


def historial(codigo, desde):
    j, p = datos.cargar(codigo, desde)
    j = j.reset_index(drop=True)
    return j, p, j[j.primera & (j.fecha >= pd.Timestamp(desde) + CALENTAMIENTO)]


def preparar(codigo, desde):
    j, _, e = historial(codigo, desde)
    X, t = modelos.variables(j), e[e.fecha >= PRUEBA]
    M = np.full((len(e), 10, 10), np.nan)
    M[(e.fecha >= PRUEBA).to_numpy()] = modelos.dixon_coles(j, t)
    return e.assign(codigo=codigo), X.loc[e.index], M


def entrenar(X, y):
    return (modelos.modelo_elo().fit(X[["elo_dif"]], y), modelos.modelo_xgb().fit(X[modelos.VARIABLES], y))


def predecir(ms, X):
    return ms[0].predict_proba(X[["elo_dif"]]), ms[1].predict_proba(X[modelos.VARIABLES])


def tabla(P, y, f):
    return pd.DataFrame({n: {"acierto": metricas.acierto(p[f], y[f]).mean(),
                             "logloss": metricas.logloss(p[f], y[f]).mean(),
                             "rps": metricas.rps(p[f], y[f]).mean()} for n, p in P.items()}).T


def main(desde=datos.DESDE):
    with Pool(2) as pool:
        r = pool.map(partial(preparar, desde=desde), datos.LIGAS, chunksize=1)
    e = pd.concat([x[0] for x in r], ignore_index=True)
    X = pd.concat([x[1] for x in r], ignore_index=True)
    M = np.concatenate([x[2] for x in r])
    y, mes = modelos.resultado(e), e.fecha.dt.to_period("M")
    P = {"goles": modelos.matriz_a_1x2(M), "elo": np.full((len(y), 3), np.nan), "ml": np.full((len(y), 3), np.nan)}
    for t in sorted(mes[e.fecha >= PRUEBA].unique()):
        a, b = (mes < t).to_numpy(), (mes == t).to_numpy()
        P["elo"][b], P["ml"][b] = predecir(entrenar(X[a], y[a]), X[b])
    P["mezcla"] = mezcla.pronostico(P)
    P["cuotas"] = modelos.cuotas(e)
    antes = (e.fecha < PRUEBA).to_numpy()
    P["frecuencia"] = np.tile(np.bincount(y[antes]) / antes.sum(), (len(y), 1))
    f = ~antes & np.all([np.isfinite(p).all(1) for p in P.values()], 0)
    print(f"Datos desde {desde}; prueba: {f.sum()} de {(~antes).sum()} partidos de 2026\n", tabla(P, y, f).round(4))

    m = P["mezcla"]
    alto, bien = m.max(1), m.argmax(1) == y
    niveles = []
    for a, b in ((0, .45), (.45, .60), (.60, 1.01)):
        q = f & (alto >= a) & (alto < b)
        niveles.append({"desde": a, "n": int(q.sum()), "dice": float(alto[q].mean()), "acierta": float(bien[q].mean())})
    C = e[["c1", "cx", "c2"]].to_numpy(float)
    z = (m * C > 1) & f[:, None]
    roi = float(np.where(np.eye(3)[y] > 0, C - 1, -1)[z].mean())
    salida = {"desde": desde, "entrenamiento": int(antes.sum()), "partidos": int(f.sum()), "tabla": tabla(P, y, f).round(5).to_dict("index"), "niveles": niveles,
              "apostar_contra_cuotas": {"apuestas": int(z.sum()), "retorno": roi}}
    mas, _ = mezcla.mercados(mezcla.ajustar_matriz(M[f], m[f]))
    real = (e.gl + e.gv).to_numpy()[f] >= 3
    print("más de 2.5: acierta", ((mas > .5) == real).mean().round(3), "| siempre lo más común", max(real.mean(), 1 - real.mean()).round(3))
    if desde == datos.DESDE:
        (Path(__file__).resolve().parent.parent / "web" / "validacion.json").write_text(json.dumps(salida, indent=1))
    print(json.dumps(salida["niveles"]), salida["apostar_contra_cuotas"])


if __name__ == "__main__":
    main(*sys.argv[1:2])
