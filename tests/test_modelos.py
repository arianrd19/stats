import numpy as np
import pandas as pd

from pronosticos import mezcla, metricas, modelos


def liga(n=120, semilla=0):
    r = np.random.default_rng(semilla)
    eq = list("ABCDEF")
    f = []
    for i in range(n):
        a, b = r.choice(eq, 2, replace=False)
        f.append((pd.Timestamp("2024-08-10") + pd.Timedelta(days=2 * i), a, b, r.poisson(1.5), r.poisson(1.1)))
    t = pd.DataFrame(f, columns=["fecha", "local", "visita", "gl", "gv"])
    return t.assign(primera=True, temporada=2024, tl=10.0, tv=9.0, pl=4.0, pv=3.0)


def test_variables_no_miran_el_futuro():
    """Cambiar un resultado no altera lo que se sabía antes de ese partido, ni en ese partido."""
    t = liga()
    u = t.copy()
    u.loc[60:, ["gl", "gv", "pl", "tl"]] = 9
    a, b = modelos.variables(t), modelos.variables(u)
    pd.testing.assert_frame_equal(a.iloc[:61], b.iloc[:61])
    assert not a.iloc[61:].equals(b.iloc[61:])


def test_goles_no_mira_el_futuro():
    t = liga()
    u = t.copy()
    obj = t.iloc[100:101]
    u.loc[100:, ["gl", "gv"]] = 7
    np.testing.assert_allclose(modelos.dixon_coles(t, obj), modelos.dixon_coles(u, obj))


def test_mezcla_y_matriz_son_coherentes():
    r = np.random.default_rng(1)
    M = r.random((5, 10, 10))
    M /= M.sum((1, 2), keepdims=True)
    p = r.dirichlet([3, 2, 2], 5)
    R = mezcla.ajustar_matriz(M, p)
    np.testing.assert_allclose(modelos.matriz_a_1x2(R), p)
    np.testing.assert_allclose(mezcla.mezclar([p, p], [.5, .5]), p)


def test_cuotas_suman_uno_y_quitan_margen():
    q = modelos.cuotas(pd.DataFrame({"c1": [1.5], "cx": [4.0], "c2": [6.5]}))
    assert abs(q.sum() - 1) < 1e-9 and q[0, 0] < 1 / 1.5


def test_rps():
    assert metricas.rps(np.array([[1., 0, 0]]), np.array([0]))[0] == 0
    assert metricas.rps(np.array([[1., 0, 0]]), np.array([2]))[0] == 1
