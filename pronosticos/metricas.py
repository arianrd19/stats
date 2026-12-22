import numpy as np


def logloss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def rps(p, y):
    """Ranked Probability Score: el estándar en fútbol. Más bajo es mejor."""
    o = np.eye(3)[y]
    return ((np.cumsum(p, 1) - np.cumsum(o, 1))[:, :2] ** 2).sum(1) / 2


def acierto(p, y):
    return p.argmax(1) == y
