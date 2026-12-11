"""The design question: a chip draws 25 W when active and nothing when idle. Running
continuously it would reach about 134 degC, far above its 85 degC limit. What duty cycle
can it sustain, and how does that depend on how long each burst lasts (the pulse period)?

    python duty_cycle_study.py               (~3 min on 4 cores)
    python duty_cycle_study.py --power 40 --limit 95
"""
import argparse, json
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thermal import Plate, PlateModel

ap = argparse.ArgumentParser()
ap.add_argument("--power", type=float, default=25.0, help="chip power while active, W")
ap.add_argument("--limit", type=float, default=85.0, help="max allowed plate temperature, degC")
ap.add_argument("--h", type=float, default=25.0, help="convection coefficient per face, W/m2K")
args = ap.parse_args()
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
PLATE = Plate(h=args.h)
PERIODS = [1, 3, 10, 30, 100, 300, 1000, 3000]

def max_duty(period):
    m = PlateModel(PLATE, 51, 31)          # 2 mm grid: < 0.01 K error (see validate.py)
    lo, hi = 0.0, 1.0
    if m.periodic_peak(args.power, 1.0, period)[0] <= args.limit:
        return period, 1.0
    for _ in range(12):                    # bisection to 0.025 % in duty
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if m.periodic_peak(args.power, mid, period)[0] <= args.limit else (lo, mid)
    return period, lo

if __name__ == "__main__":
    m = PlateModel(PLATE, 51, 31)
    T_cont = m.steady(args.power).max()
    P_cont = args.power * (args.limit - PLATE.T_amb) / (T_cont - PLATE.T_amb)   # linear problem
    with Pool(4) as pool:
        res = pool.map(max_duty, PERIODS)
    rows = [dict(period_s=p, max_duty=round(d, 4), max_on_time_s=round(p * d, 2)) for p, d in res]
    for r in rows: print(r)
    summary = dict(power_W=args.power, limit_C=args.limit, T_amb=PLATE.T_amb, h=args.h, tau_s=PLATE.tau,
                   T_continuous_C=round(float(T_cont), 2), max_continuous_power_W=round(P_cont, 2),
                   average_power_rule_duty=round(P_cont / args.power, 4), cases=rows)
    json.dump(summary, open(f"figures/duty_cycle_{args.power:g}W.json", "w"), indent=2)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    pr = [r["period_s"] for r in rows]; du = [100 * r["max_duty"] for r in rows]
    a.semilogx(pr, du, "o-", color="#0b6e8a", lw=2, label="Simulated limit")
    a.axhline(100 * P_cont / args.power, color="#7b8794", ls="--", lw=1)
    a.text(pr[0], 100 * P_cont / args.power + 2, "average-power rule (fast pulses)", color="#3a4550", fontsize=8)
    a.axvline(PLATE.tau, color="#c2410c", ls=":", lw=1); a.text(PLATE.tau * 1.1, 62, f"plate time constant\n{PLATE.tau:.0f} s", color="#c2410c", fontsize=8)
    a.set_xlabel("Pulse period (s)"); a.set_ylabel("Max safe duty cycle (%)"); a.set_ylim(0, 100)
    a.set_title(f"{args.power:g} W bursts, plate kept below {args.limit:g} °C"); a.grid(alpha=.4, which="both")
    for period, col in ((30, "#0b6e8a"), (1000, "#c2410c")):
        duty = dict(res)[period]
        _, (t, Tm) = m.periodic_peak(args.power, duty, period)
        t2 = np.concatenate([t, t + period]) / period; T2 = np.concatenate([Tm, Tm])
        b.plot(t2, T2, color=col, lw=1.8, label=f"period {period} s, duty {100*duty:.0f} %")
    b.axhline(args.limit, color="k", ls="--", lw=1); b.text(0.02, args.limit + 0.5, f"limit {args.limit:g} °C", fontsize=8)
    b.set_xlabel("Time (cycles)"); b.set_ylabel("Peak plate temperature (°C)"); b.set_title("Two cycles at the safe limit")
    b.grid(alpha=.4); b.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout(); fig.savefig(f"figures/duty_cycle_{args.power:g}W.png")
