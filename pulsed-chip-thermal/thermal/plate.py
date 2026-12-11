"""Transient heat spreading in a thin metal plate under a chip.

Thin-plate (fin) equation, temperature uniform through the thickness t:
    rho c t dT/dt = k t lap(T) + q(x, y, t) - 2 h (T - T_amb)
q is the chip's heat flux (W/m^2) over its footprint; both faces lose heat by convection
(coefficient h); plate edges are insulated.

Vertex-centred finite differences (insulated edges by mirror nodes), implicit in time
(backward Euler or Crank-Nicolson) with one sparse LU factorisation per time step size.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class Plate:
    Lx: float = 0.100        # m
    Ly: float = 0.060
    t: float = 0.003
    k: float = 205.0         # W/m K, aluminium
    rho: float = 2700.0
    cp: float = 900.0
    h: float = 25.0          # W/m^2 K, natural convection, each face
    T_amb: float = 40.0      # degC, inside an equipment case
    chip_x: float = 0.030    # chip centre
    chip_y: float = 0.030
    chip_a: float = 0.020    # chip side length (square)

    @property
    def tau(self):
        """Lumped thermal time constant of the plate, s."""
        return self.rho * self.cp * self.t / (2 * self.h)


class PlateModel:
    def __init__(self, plate, nx=101, ny=61):
        self.p = plate; self.nx, self.ny = nx, ny
        self.x = np.linspace(0, plate.Lx, nx); self.y = np.linspace(0, plate.Ly, ny)
        self.dx = self.x[1] - self.x[0]; self.dy = self.y[1] - self.y[0]
        X, Y = np.meshgrid(self.x, self.y); self.X, self.Y = X, Y
        # control-volume weights (half / quarter cells on edges / corners)
        wx = np.full(nx, self.dx); wx[[0, -1]] /= 2
        wy = np.full(ny, self.dy); wy[[0, -1]] /= 2
        self.W = np.outer(wy, wx)
        # chip footprint as an area fraction of each control volume (exact overlap)
        fx = self._overlap(self.x, self.dx, plate.chip_x, plate.chip_a)
        fy = self._overlap(self.y, self.dy, plate.chip_y, plate.chip_a)
        self.chip_area = np.outer(fy, fx)                 # m^2 of chip in each cell
        self.A = self._operator()

    @staticmethod
    def _overlap(c, d, centre, a):
        lo = np.maximum(c - d / 2, 0); hi = np.minimum(c + d / 2, c[-1])
        return np.clip(np.minimum(hi, centre + a / 2) - np.maximum(lo, centre - a / 2), 0, None)

    def _operator(self):
        """Matrix L with  C dT/dt = L T + b, written per control volume (W/K)."""
        p, nx, ny = self.p, self.nx, self.ny
        N = nx * ny; idx = np.arange(N).reshape(ny, nx)
        rows, cols, vals = [], [], []
        for j in range(ny):
            for i in range(nx):
                me = idx[j, i]
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < nx and 0 <= jj < ny:
                        if di:   # conductance = k t (face length) / (node spacing)
                            g = p.k * p.t * (self.dy if 0 < j < ny - 1 else self.dy / 2) / self.dx
                        else:
                            g = p.k * p.t * (self.dx if 0 < i < nx - 1 else self.dx / 2) / self.dy
                        rows += [me, me]; cols += [idx[jj, ii], me]; vals += [g, -g]
        L = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
        L = L - sp.diags(2 * p.h * self.W.ravel())
        return L.tocsc()

    @property
    def C(self):
        p = self.p
        return p.rho * p.cp * p.t * self.W.ravel()

    def source(self, power):
        """W into each control volume for a given chip power."""
        return (power * self.chip_area / self.chip_area.sum()).ravel() + 2 * self.p.h * self.p.T_amb * self.W.ravel()

    def steady(self, power):
        return spla.spsolve(-self.A, self.source(power)).reshape(self.ny, self.nx)

    def stepper(self, dt, theta=0.5):
        """theta = 1: backward Euler, 0.5: Crank-Nicolson."""
        C = sp.diags(self.C / dt)
        lu = spla.splu((C - theta * self.A).tocsc())
        R = (C + (1 - theta) * self.A).tocsr()
        def step(T, b_new, b_old):
            return lu.solve(R @ T + theta * b_new + (1 - theta) * b_old)
        return step

    def heat_out(self, T):
        return float((2 * self.p.h * (T - self.p.T_amb) * self.W).sum())

    # ---- pulsed operation -------------------------------------------------
    def periodic_peak(self, P_on, duty, period, steps_per_period=200, tol=0.01, max_cycles=400):
        """Run a square-wave load (P_on for duty*period, then off) to periodic steady state.
        Returns (peak temperature, history of the last cycle as (t, Tmax))."""
        dt = period / steps_per_period
        n_on = int(round(duty * steps_per_period))
        step = self.stepper(dt, theta=1.0 if dt > self.p.tau / 20 else 0.5)
        T = self.steady(P_on * duty).ravel()          # start from the mean-power state
        b_on, b_off = self.source(P_on), self.source(0.0)
        last_peak = None
        b_prev = b_off if n_on < steps_per_period else b_on
        for cyc in range(max_cycles):
            hist = []
            for s in range(steps_per_period):
                b_new = b_on if s < n_on else b_off
                T = step(T, b_new, b_prev); b_prev = b_new
                hist.append(T.max())
            peak = max(hist)
            if last_peak is not None and abs(peak - last_peak) < tol:
                break
            last_peak = peak
        t = np.arange(1, steps_per_period + 1) * dt
        return peak, (t, np.array(hist))
