"""Genera los pronósticos de las próximas jornadas -> web/pronosticos.js
Uso: python -m pronosticos.generar [--sin-descargar]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import datos, mezcla, modelos
from .validar import entrenar, historial, predecir

WEB = Path(__file__).resolve().parent.parent / "web"
VISIBLES = {"Nottm Forest": "Nottingham Forest", "Man United": "Manchester United", "Man City": "Manchester City",
            "Ath Bilbao": "Athletic Club", "Ath Madrid": "Atlético Madrid", "La Coruna": "Deportivo La Coruña",
            "Espanol": "Espanyol", "Santander": "Racing Santander", "Vallecano": "Rayo Vallecano",
            "Betis": "Real Betis", "Sociedad": "Real Sociedad", "Alaves": "Alavés", "Malaga": "Málaga",
            "FC Koln": "Colonia", "Bayern Munich": "Bayern Múnich", "MGladbach": "Gladbach",
            "Ein Frankfurt": "Eintracht Frankfurt", "Hamburg": "Hamburgo", "Paris SG": "PSG"}


def main(jornadas=2):
    datos.descargar(forzar="--sin-descargar" not in sys.argv)
    ligas, hist = {}, []
    for c in datos.LIGAS:
        j, p, e = historial(c, datos.DESDE)
        hoy = j[j.primera].fecha.max()
        p = p[p.fecha >= hoy]  # incluye los que faltan de una fecha a medio jugar
        p = p[p.jornada.isin(p.jornada.unique()[:jornadas])].reset_index(drop=True)
        X = modelos.variables(pd.concat([j, p], ignore_index=True))
        hist.append((X.loc[e.index], modelos.resultado(e)))
        ligas[c] = (j, p, X.iloc[len(j):], hoy)
    ms = entrenar(pd.concat([h[0] for h in hist]), np.concatenate([h[1] for h in hist]))

    salida = {"desde": datos.DESDE, "ligas": {}}
    for c, (j, p, X, hoy) in ligas.items():
        if p.empty:  # temporada terminada
            salida["ligas"][c] = {"nombre": datos.LIGAS[c][0], "datos_hasta": str(hoy.date()), "partidos": []}
            continue
        m = modelos.ajustar_dixon_coles(j, hoy + pd.Timedelta(days=1))
        M = np.stack([np.asarray(m.predict(r.local, r.visita, max_goals=10).grid)[:10, :10] for r in p.itertuples()])
        M /= M.sum((1, 2), keepdims=True)
        P = {"goles": modelos.matriz_a_1x2(M)}
        P["elo"], P["ml"] = predecir(ms, X)
        F = mezcla.pronostico(P)
        R = mezcla.ajustar_matriz(M, F)
        mas, _ = mezcla.mercados(R)
        filas = []
        for i, r in enumerate(p.itertuples()):
            g = np.argsort(-R[i].ravel())[:3]
            filas.append({"hora": r.hora, "jornada": r.jornada, "estadio": r.estadio,
                          "local": VISIBLES.get(r.local, r.local), "visita": VISIBLES.get(r.visita, r.visita),
                          "p": F[i].round(4).tolist(), "goles": P["goles"][i].round(4).tolist(),
                          "elo": P["elo"][i].round(4).tolist(), "ml": P["ml"][i].astype(float).round(4).tolist(),
                          "mas25": round(float(mas[i]), 4),
                          "marcadores": [[int(k // 10), int(k % 10), round(float(R[i].ravel()[k]), 4)] for k in g]})
        salida["ligas"][c] = {"nombre": datos.LIGAS[c][0], "datos_hasta": str(hoy.date()), "partidos": filas}
        print(datos.LIGAS[c][0], len(filas), "partidos; datos hasta", hoy.date())
    v = WEB / "validacion.json"
    salida["validacion"] = json.loads(v.read_text()) if v.exists() else None
    (WEB / "pronosticos.js").write_text("window.PRONOSTICOS = " + json.dumps(salida, ensure_ascii=False, indent=1) + ";\n")


if __name__ == "__main__":
    main()
