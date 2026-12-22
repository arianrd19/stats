"""Descarga y une los datos: histórico (2000-hoy), temporada actual y próximos partidos."""
import json
import urllib.request
from pathlib import Path

import pandas as pd

DESDE = "2025-01-01"  # el modelo solo usa partidos desde esta fecha
CARPETA = Path(__file__).resolve().parent.parent / "datos"
FUENTES = {
    "historico.csv": "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv",
    "resultados.json": "https://raw.githubusercontent.com/Hicruben/theopenmodel/main/data/results-2026.json",
    "calendario.json": "https://raw.githubusercontent.com/Hicruben/theopenmodel/main/data/fixtures-2026.json",
}
# código -> (nombre, primera, segunda, clave en el calendario)
LIGAS = {
    "ENG": ("Premier League", "E0", "E1", "premier-league"),
    "ESP": ("LaLiga", "SP1", "SP2", "la-liga"),
    "ITA": ("Serie A", "I1", "I2", "serie-a"),
    "GER": ("Bundesliga", "D1", "D2", "bundesliga"),
    "FRA": ("Ligue 1", "F1", "F2", "ligue-1"),
}
# Cada fuente escribe los equipos a su manera; aquí se unifican.
NOMBRES = {
    "Nott'm Forest": "Nottm Forest", "Nottingham Forest": "Nottm Forest", "Manchester United": "Man United",
    "Manchester City": "Man City", "Hull City": "Hull",
    "Athletic Club": "Ath Bilbao", "Atletico Madrid": "Ath Madrid", "Celta Vigo": "Celta",
    "Deportivo La Coruna": "La Coruna", "Espanyol": "Espanol", "Racing Santander": "Santander",
    "Rayo Vallecano": "Vallecano", "Real Betis": "Betis", "Real Sociedad": "Sociedad",
    "AC Milan": "Milan", "AS Roma": "Roma",
    "1. FC Köln": "FC Koln", "1899 Hoffenheim": "Hoffenheim", "Bayer Leverkusen": "Leverkusen",
    "Bayern München": "Bayern Munich", "Borussia Dortmund": "Dortmund",
    "Borussia Mönchengladbach": "MGladbach", "M'gladbach": "MGladbach", "Eintracht Frankfurt": "Ein Frankfurt",
    "FC Augsburg": "Augsburg", "FC Schalke 04": "Schalke 04", "FSV Mainz 05": "Mainz",
    "Hamburger SV": "Hamburg", "SC Freiburg": "Freiburg", "SC Paderborn 07": "Paderborn",
    "SV Elversberg": "Elversberg", "VfB Stuttgart": "Stuttgart", "Preußen Münster": "Preussen Munster",
    "Estac Troyes": "Troyes", "Paris Saint Germain": "Paris SG", "Stade Brestois 29": "Brest",
}
COLUMNAS = ["fecha", "liga", "local", "visita", "gl", "gv", "c1", "cx", "c2", "tl", "tv", "pl", "pv"]


def descargar(forzar=False):
    CARPETA.mkdir(exist_ok=True)
    for nombre, url in FUENTES.items():
        destino = CARPETA / nombre
        if forzar or not destino.exists():
            urllib.request.urlretrieve(url, destino)


def temporada(fechas):
    """2025 = temporada 2025-26. El corte es en agosto porque la 2019-20 acabó a fines de julio."""
    return fechas.dt.year - (fechas.dt.month < 8)


def cargar(codigo="ENG", desde=DESDE):
    """Devuelve (jugados, proximos). `jugados` incluye la segunda división para conocer a los ascendidos."""
    _, liga, segunda, clave = LIGAS[codigo]
    h = pd.read_csv(CARPETA / "historico.csv", low_memory=False)
    h = h[h.Division.isin([liga, segunda])].rename(columns={
        "MatchDate": "fecha", "Division": "liga", "HomeTeam": "local", "AwayTeam": "visita",
        "FTHome": "gl", "FTAway": "gv", "OddHome": "c1", "OddDraw": "cx", "OddAway": "c2",
        "HomeShots": "tl", "AwayShots": "tv", "HomeTarget": "pl", "AwayTarget": "pv"})[COLUMNAS]
    h["fecha"] = pd.to_datetime(h.fecha)

    crudo = json.loads((CARPETA / "resultados.json").read_text())
    # La fuente trae algún "resultado" con fecha futura: no es fiable y se descarta.
    res = {k: r for k, r in crudo["results"].items() if r["date"][:10] <= crudo["updated"][:10]}
    # Resultados y calendario usan nombres distintos: se toma siempre el del calendario, por id.
    cal = json.loads((CARPETA / "calendario.json").read_text())[clave]
    nombres = {str(f["id"]): (f["home"], f["away"]) for f in cal}
    act = pd.DataFrame([{
        "fecha": pd.Timestamp(r["date"][:10]), "liga": liga, "local": nombres[k][0], "visita": nombres[k][1],
        "gl": r["hg"], "gv": r["ag"], "c1": r.get("odds", {}).get("h"),
        "cx": r.get("odds", {}).get("d"), "c2": r.get("odds", {}).get("a")}
        for k, r in res.items() if r["league"] == clave and k in nombres])

    for t in (h, act):
        t["local"] = t.local.str.strip().replace(NOMBRES)
        t["visita"] = t.visita.str.strip().replace(NOMBRES)
        t["temporada"] = temporada(t.fecha)
    # Un partido puede venir en ambas fuentes: se queda el histórico.
    j = pd.concat([h, act], ignore_index=True).dropna(subset=["gl", "gv"])
    j = j.drop_duplicates(["temporada", "liga", "local", "visita"], keep="first")
    j[["gl", "gv"]] = j[["gl", "gv"]].astype(int)
    j = j[j.fecha >= desde]
    j["primera"] = j.liga == liga
    j = j.sort_values(["fecha", "liga", "local"], kind="stable").reset_index(drop=True)

    p = pd.DataFrame([{"hora": f["date"], "fecha": pd.Timestamp(f["date"][:10]), "liga": liga,
                       "local": f["home"], "visita": f["away"], "estadio": f.get("venue"),
                       "jornada": f.get("round", "").split(" - ")[-1]}
                      for f in cal if str(f["id"]) not in crudo["results"]],
                     columns=["hora", "fecha", "liga", "local", "visita", "estadio", "jornada"])
    p["local"], p["visita"] = p.local.replace(NOMBRES), p.visita.replace(NOMBRES)
    p["fecha"] = pd.to_datetime(p.fecha)
    p["temporada"], p["primera"] = temporada(p.fecha), True
    return j, p.sort_values(["hora", "local"]).reset_index(drop=True)
