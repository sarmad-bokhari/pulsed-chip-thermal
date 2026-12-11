"""Exact solution of the thin-plate equation for a rectangular plate with insulated edges
and a rectangular heat source switched on at t = 0 (double cosine series).

Each mode cos(m pi x/Lx) cos(n pi y/Ly) obeys
    rho c t da/dt = -(k t lambda^2 + 2h) a + q_mn,   lambda^2 = (m pi/Lx)^2 + (n pi/Ly)^2
so a_mn(t) = q_mn / K_mn * (1 - exp(-K_mn t / (rho c t))).
"""
import numpy as np


def _cos_integral(m, L, a, b):
    if m == 0:
        return b - a
    k = m * np.pi / L
    return (np.sin(k * b) - np.sin(k * a)) / k


def series_solution(plate, power, x, y, t=np.inf, modes=200):
    p = plate
    q = power / p.chip_a**2
    x1, x2 = p.chip_x - p.chip_a / 2, p.chip_x + p.chip_a / 2
    y1, y2 = p.chip_y - p.chip_a / 2, p.chip_y + p.chip_a / 2
    X, Y = np.meshgrid(x, y); theta = np.zeros_like(X)
    for m in range(modes):
        Ix = _cos_integral(m, p.Lx, x1, x2); em = 1 if m == 0 else 2
        cx = np.cos(m * np.pi * X / p.Lx)
        for n in range(modes):
            Iy = _cos_integral(n, p.Ly, y1, y2); en = 1 if n == 0 else 2
            qmn = q * em * en * Ix * Iy / (p.Lx * p.Ly)
            K = p.k * p.t * ((m * np.pi / p.Lx) ** 2 + (n * np.pi / p.Ly) ** 2) + 2 * p.h
            amp = qmn / K
            if np.isfinite(t):
                amp *= 1 - np.exp(-K * t / (p.rho * p.cp * p.t))
            theta += amp * cx * np.cos(n * np.pi * Y / p.Ly)
    return p.T_amb + theta
