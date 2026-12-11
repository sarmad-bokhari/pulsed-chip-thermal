"""Prove the solver against the exact double-cosine-series solution.
    python validate.py      (~30 s)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thermal import Plate, PlateModel, series_solution

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
BLUE, ORANGE = "#0b6e8a", "#c2410c"
p = Plate(); P = 10.0; out = {}

# 1. steady state: grid convergence and energy balance
conv = []
for nx, ny in ((26, 16), (51, 31), (101, 61), (201, 121)):
    m = PlateModel(p, nx, ny); T = m.steady(P); ex = series_solution(p, P, m.x, m.y, modes=300)
    conv.append(dict(nx=nx, ny=ny, h_mm=round(m.dx * 1e3, 3), max_error_K=float(np.abs(T - ex).max()),
                     T_peak=round(float(T.max()), 3), heat_out_W=round(m.heat_out(T), 6)))
    print(conv[-1])
out["steady_grid_study"] = conv

# 2. transient warm-up from ambient, Crank-Nicolson, dt = 1 s
m = PlateModel(p); step = m.stepper(1.0); T = np.full(m.nx * m.ny, p.T_amb); b = m.source(P)
times, peak, peak_ex = [0.0], [p.T_amb], [p.T_amb]
cx = np.argmin(abs(m.x - p.chip_x)); cy = np.argmin(abs(m.y - p.chip_y))
check = {}
for k in range(1, 901):
    T = step(T, b, b)
    if k % 20 == 0:
        times.append(k); Tg = T.reshape(m.ny, m.nx); peak.append(Tg[cy, cx])
        peak_ex.append(series_solution(p, P, [m.x[cx]], [m.y[cy]], t=k, modes=150)[0, 0])
    if k in (60, 300):
        check[k] = float(np.abs(T.reshape(m.ny, m.nx) - series_solution(p, P, m.x, m.y, t=k, modes=300)).max())
out["transient_max_error_K"] = check; out["tau_s"] = p.tau
print(check)
json.dump(out, open("figures/validation.json", "w"), indent=2)

m = PlateModel(p); T = m.steady(P); ex = series_solution(p, P, m.x, m.y, modes=300)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
a = axs[0]; lv = np.linspace(T.min(), T.max(), 16)
cf = a.contourf(m.X * 1e3, m.Y * 1e3, T, lv, cmap="magma")
a.contour(m.X * 1e3, m.Y * 1e3, ex, lv[1::2], colors="w", linewidths=0.7, linestyles="--")
a.set_aspect("equal"); a.set_title("Steady 10 W: FD (colour) vs exact (white)"); a.set_xlabel("x (mm)"); a.set_ylabel("y (mm)")
fig.colorbar(cf, ax=a, label="T (°C)", shrink=0.8)
a = axs[1]; h = [c["h_mm"] for c in conv]; e = [c["max_error_K"] for c in conv]
a.loglog(h, e, "o-", color=BLUE, label="Max error vs exact")
a.loglog(h, [e[0] * (hi / h[0]) ** 2 for hi in h], "--", color="#7b8794", label="2nd-order slope")
a.set_xlabel("Grid spacing (mm)"); a.set_ylabel("Max |T − T_exact| (K)"); a.set_title("Grid convergence"); a.grid(alpha=.4, which="both"); a.legend(frameon=False)
a = axs[2]
a.plot(np.array(times) / 60, peak, color=BLUE, lw=2, label="Crank–Nicolson, Δt = 1 s")
a.plot(np.array(times[::3]) / 60, peak_ex[::3], "o", mfc="none", color=ORANGE, label="Exact series")
a.set_xlabel("Time (min)"); a.set_ylabel("Chip-centre T (°C)"); a.set_title("Warm-up after switch-on"); a.grid(alpha=.4); a.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("figures/validation.png")
