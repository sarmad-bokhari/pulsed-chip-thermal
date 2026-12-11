# Pulsed Chip Thermal Limits: how hard can a chip work in bursts?

A 25 W chip on an aluminium heat spreader would reach **134 °C** if it ran continuously, far above its 85 °C limit. It can still run at full power **in bursts**. This project finds the largest safe duty cycle for any burst length, using a transient heat-spreading solver that matches an exact analytical solution to **0.001 K**.

![Max safe duty cycle vs pulse period](figures/duty_cycle_25W.png)

**Result:** with short bursts (period of a few seconds) the chip can be active about **45 %** of the time. The usual "average power" rule of thumb says 48 %, so it is slightly optimistic, because the spot under the chip heats faster than the whole plate. For long bursts the limit is the length of a single burst instead: about **80 s at 25 W**, whatever the rest time. The changeover sits around the plate's thermal time constant, 146 s.

## The engineering problem

| | |
|---|---|
| Heat spreader | Aluminium plate, 100 × 60 × 3 mm, edges insulated |
| Chip | 20 × 20 mm footprint at (30, 30) mm, 25 W while active, 0 W while idle |
| Cooling | Convection on both faces, h = 25 W/m²K (light airflow), air at 40 °C (inside a case) |
| Limit | Plate temperature ≤ 85 °C at all times |
| Question | Max duty cycle vs pulse period (1 s to 50 min) |

| Pulse period | Max safe duty | Longest burst |
|---:|---:|---:|
| 1 s | 46.7 % | 0.5 s |
| 10 s | 43.2 % | 4.3 s |
| 30 s | 40.8 % | 12 s |
| 100 s | 34.2 % | 34 s |
| 300 s | 22.2 % | 67 s |
| 1000 s | 8.2 % | 82 s |
| 3000 s | 2.7 % | 82 s |

Maximum continuous power for the same limit: **12.0 W**.

## Method

Thin-plate (fin) energy equation, temperature uniform through the 3 mm thickness:

```
ρ c t ∂T/∂t = k t ∇²T + q(x, y, t) − 2h (T − T_amb)
```

* Vertex-centred finite volumes; insulated edges; the chip's footprint is spread over cells by exact area overlap, so the power is exact on any grid
* Implicit time stepping: Crank–Nicolson for accuracy, backward Euler when the step is large compared with the plate time constant (stable and non-oscillating); one sparse LU per step size
* Periodic steady state: each run starts from the mean-power temperature field and repeats cycles until the peak changes by less than 0.01 K
* Max duty found by bisection (12 halvings, 0.02 % resolution)

## Validation against an exact solution

For a rectangular plate with insulated edges and a rectangular heat source, the thin-plate equation has an exact double-cosine-series solution, for both the steady state and the warm-up after switch-on (`thermal/analytic.py`).

| Grid | Spacing | Max error vs exact (10 W steady) |
|---:|---:|---:|
| 26 × 16 | 4 mm | 0.013 K |
| 51 × 31 | 2 mm | 0.0035 K |
| 101 × 61 | 1 mm | 0.00089 K |
| 201 × 121 | 0.5 mm | 0.00022 K |

The error falls 4× per halving of the grid spacing (2nd order). The transient warm-up (Crank–Nicolson, Δt = 1 s) stays within 0.002 K of the exact series at every time checked. Heat in equals heat convected out to machine precision. The duty-cycle study uses the 2 mm grid.

![Validation](figures/validation.png)

## Limitations

* Fixed, uniform h. A real h varies over the plate and with temperature; take it from a correlation or a measurement and pass it with `--h`
* No radiation (adds a few W/m²K at these temperatures, also conservative)
* Junction-to-plate resistance not included: the limit here is the plate under the chip. To get junction temperature, add P × R_jc from the datasheet

## Run it

```bash
pip install -r requirements.txt
python validate.py                                # exact-solution checks and figure (~30 s)
python duty_cycle_study.py                        # 25 W bursts, 85 °C limit (~15 s)
python duty_cycle_study.py --power 40 --limit 95 --h 50
```

## Project structure

```
thermal/plate.py      plate model, implicit stepping, periodic-steady-state runner
thermal/analytic.py   exact double-cosine-series solution
validate.py           grid study, transient check, figure
duty_cycle_study.py   the engineering study
```

## About

Mechanical engineer working in CFD, FEA, heat transfer and numerical simulation (Python, MATLAB). I take on thermal analysis projects. Contact: [Fiver Link](https://www.fiverr.com/sarmadbokhari)
