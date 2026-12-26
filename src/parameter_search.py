"""
Search of the eleven-parameter space for the largest consequence of ignoring
the coupling (Section 3.8).

Two measures are tracked: the loss in USD per kW, and the loss as a percentage
of net present value. The percentage is ill-conditioned where NPV is close to
zero, so it is maximised over cases with an NPV of at least 10 % of capital
cost (70 USD per kW).

  corners   all 2^11 combinations of range ends
  random    scrambled Sobol sample of the ranges
  optimiser differential evolution, separately for each measure

Usage:  python parameter_search.py SITE [SITE ...]
"""
import itertools
import sys
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
from coupled_model import *

THERMAL = ("Ea", "U0", "U1", "eps_h", "a", "rate")
ECON = ("Rbase", "disc", "cclean", "price", "esc")
KEYS = THERMAL + ECON
LO = np.array([RANGES[k][0] for k in KEYS])
HI = np.array([RANGES[k][1] for k in KEYS])
FLOOR = 0.10 * CAPEX


def grids(rate):
    first = 60 if rate > 0.003 else 130
    return (np.arange(4, first + 1), np.arange(4, 251))


def run(site, q, fw, econ=None):
    """Evaluate one thermal set for one or several economic sets."""
    econ = [q] if econ is None else [dict(q, **e) for e in econ]
    out, todo = [None] * len(econ), list(range(len(econ)))
    for grid in grids(q["rate"]):
        if not todo:
            break
        E, A = cycle_sums(day_tables(site, q, int(grid[-1]), fw=fw), grid)
        left = []
        for i in todo:
            r = summary(*npv_curves(E, A, grid, econ[i]), grid)
            if max(r["opt"], r["blind"]) > grid[-1] - 5 and grid[-1] < 250:
                left.append(i)
            else:
                out[i] = r
        todo = left
    return out


def show(tag, r, q):
    print(f"  {tag:<34} loss {r['loss']:.3f} USD/kW  NPV {r['npv']:.0f}  penalty {r['pen']:.4f} %"
          f"  {r['blind']}>{r['opt']} d  " + " ".join(f"{k}={q[k]:.4g}" for k in KEYS), flush=True)


def search(site, fw):
    best = dict(loss=(-1, None, None), pen=(-1, None, None))
    npos = [0, 0]

    def note(r, q):
        npos[0] += 1
        if r["loss"] > best["loss"][0]:
            best["loss"] = (r["loss"], r, q)
        if r["npv"] >= FLOOR:
            npos[1] += 1
            if r["pen"] > best["pen"][0]:
                best["pen"] = (r["pen"], r, q)

    econ = [dict(zip(ECON, c)) for c in itertools.product(*(RANGES[k] for k in ECON))]
    for c in itertools.product(*(RANGES[k] for k in THERMAL)):
        q = dict(zip(THERMAL, c))
        for e, r in zip(econ, run(site, dict(q, **econ[0]), fw, econ)):
            note(r, dict(q, **e))
    show("corners, largest loss", *best["loss"][1:])
    show("corners, largest penalty", *best["pen"][1:])

    X = LO + (HI - LO) * qmc.Sobol(len(KEYS), seed=1).random(2048)
    pens, losses = [], []
    for x in X:
        q = dict(zip(KEYS, map(float, x)))
        r = run(site, q, fw)[0]
        note(r, q); losses.append(r["loss"])
        if r["npv"] >= FLOOR:
            pens.append(r["pen"])
    print("  random sample: n = %d, viable %d; penalty median %.4f, 95th %.4f, 99th %.4f, max %.4f %%; "
          "loss max %.3f USD/kW" % (len(X), len(pens), *np.percentile(pens, [50, 95, 99, 100]), max(losses)), flush=True)

    for key in ("loss", "pen"):
        def f(x):
            q = dict(zip(KEYS, map(float, x)))
            r = run(site, q, fw)[0]
            if key == "pen" and r["npv"] < FLOOR:
                return 0.0
            note(r, q)
            return -r[key]
        x0 = np.clip([best[key][2][k] for k in KEYS], LO, HI)
        differential_evolution(f, list(zip(LO - 1e-12, HI + 1e-12)), x0=x0, popsize=6, maxiter=30,
                               tol=1e-8, seed=2, polish=False)
        show("after optimiser, largest " + key, *best[key][1:])


if __name__ == "__main__":
    for site in sys.argv[1:] or SITES:
        for lab, fw in (("10 m wind", 1.0), ("3 m wind", F3M)):
            print(f"{site}, {lab}", flush=True)
            search(site, fw)
