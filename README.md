# stats: pronósticos de fútbol

Probabilidades de local, empate y visita para las próximas dos jornadas de Premier League, LaLiga,
Serie A, Bundesliga y Ligue 1. Une tres lógicas y las muestra en una página simple.

| Lógica | Peso | Qué mira |
|---|---|---|
| Goles (Dixon-Coles, con `penaltyblog`) | 50 % | Ataque y defensa de cada equipo; lo reciente pesa más |
| Elo | 25 % | Fuerza general, con margen de goles |
| Machine learning (XGBoost) | 25 % | Elo, forma, goles, casa/fuera y descanso |

Las cuotas **no** entran en el pronóstico: sirven para compararlo.

## Uso

```bash
pip install -r requirements.txt
python -m pronosticos.generar     # descarga datos y actualiza web/pronosticos.js
python -m pronosticos.validar     # repite la validación y actualiza web/validacion.json
pytest
```

Después abre `web/index.html`. Ejecuta `validar` antes que `generar` si cambias el modelo.

## Actualización automática

`.github/workflows/actualizar.yml` regenera los pronósticos cada día a las 7:17 (hora de Lima) y publica
`web/` en GitHub Pages: <https://arianrd19.github.io/stats/>. También corre con cada cambio en `main`, o a mano
desde Actions > Actualizar pronósticos > Run workflow.

La primera vez hay que activar Pages en Settings > Pages > Source: **GitHub Actions**.
GitHub pausa las tareas programadas tras 60 días sin actividad en el repo; se reactivan desde Actions.
La validación no se repite a diario: sus cifras son las de la tabla de abajo.

## Resultados: 1692 partidos de 2026

Cada mes se pronostica solo con partidos anteriores. El modelo usa datos desde el 1 de enero de 2025
(`DESDE` en `pronosticos/datos.py`).

| | Acierto | Log loss | RPS |
|---|---|---|---|
| Cuotas | 53.3 % | 0.981 | 0.199 |
| Goles solo | 51.3 % | 1.000 | 0.205 |
| **Mezcla** | **50.8 %** | **1.000** | **0.205** |
| Elo solo | 50.2 % | 1.007 | 0.207 |
| Machine learning solo | 49.9 % | 1.015 | 0.210 |
| Siempre el local | 43.6 % | 1.073 | 0.230 |

Con historial desde 2003 la mezcla llega a 51.8 % y 0.996 en los mismos partidos
(`python -m pronosticos.validar 2003-08-01`).

## Límites

- No supera a las cuotas. Apostar donde el modelo veía ventaja perdió cerca de 14 % en 2026.
- "Más de 2.5 goles" no mejora a elegir siempre lo más común (55.9 % contra 56.0 %).
- Los pesos 50/25/25 se eligieron con temporadas 2016-17 a 2023-24.
- No conoce lesiones, alineaciones ni fichajes, ni partidos de copa (afecta al descanso).
- Los tiros a puerta mejoraron el modelo en las pruebas, pero la fuente no los trae desde septiembre de 2026.
- La temporada 2026-27 está fija en las URL de `datos.py`; hay que cambiarlas para la siguiente.

## Fuentes

- [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data-2000-2025) (MIT)
- [The Open Model](https://theopenmodel.com): resultados y calendario
- [penaltyblog](https://github.com/martineastwood/penaltyblog) (MIT)
