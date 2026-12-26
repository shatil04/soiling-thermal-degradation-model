"""
Coupled optical-thermal-degradation-economic model with exact phase averaging.

The net present value of a cleaning interval is averaged over every possible
start offset of the cleaning cycle (0 ... interval-1 days), so that the result
does not depend on where the cycle falls against the meteorological year.

For each day of the year and each number of days since the last clean, the
daily energy and the daily acceleration-factor sum are computed once. Any
interval and offset is then assembled by table look-up, which makes the full
offset average as cheap as a single-phase evaluation.
"""

import numpy as np
import pandas as pd
import tmy_loader as T

SB, KB_EV = 5.670374419e-8, 8.617333262e-5
ALPHA, ETA, GAMMA = 0.90, 0.21, -0.0040
EPSC, LIFE, CAPEX, OPEX, SLMAX = 0.89, 25, 700.0, 12.0, 0.45
F3M = float(np.log(3.0 / 0.03) / np.log(10.0 / 0.03))   # 10 m -> 3 m, log profile

SITES = {
    "Riyadh":  dict(f="riyadh_tmy.csv",  lat=24.71, lon=46.68, rate=0.0045, a=0.40),
    "Jodhpur": dict(f="jodhpur_tmy.csv", lat=26.24, lon=73.02, rate=0.0025, a=0.35),
    "Dhaka":   dict(f="dhaka_tmy.csv",   lat=23.81, lon=90.41, rate=0.0018, a=0.65),
    "Seville": dict(f="seville_tmy.csv", lat=37.39, lon=-5.99, rate=0.0008, a=0.30),
}
BASE = dict(Ea=0.90, Rbase=0.0055, U0=25.0, U1=6.84, eps_h=0.64, disc=0.07,
            cclean=0.55, price=0.055, esc=0.02)
ADVERSE = dict(Ea=1.10, Rbase=0.0080, U0=15.0, U1=4.00, eps_h=0.55, disc=0.04,
               cclean=0.25, price=0.100, esc=0.04, a=0.98, rate=0.0080)
RANGES = dict(Ea=(0.70, 1.10), Rbase=(0.0030, 0.0080), U0=(15.0, 30.0),
              U1=(4.00, 9.00), eps_h=(0.55, 0.75), disc=(0.04, 0.10),
              cclean=(0.25, 1.50), price=(0.030, 0.100), esc=(0.00, 0.04),
              a=(0.10, 0.98), rate=(0.0005, 0.0080))

W = {}
for _k, _s in SITES.items():
    _d = pd.read_csv("../data/" + _s["f"], index_col=0, parse_dates=True)
    _p = T.compute_poa(_d, _s["lat"], _s["lon"])
    W[_k] = dict(poa=_p, tamb=_d["temp_air"].values, wind=_d["wind_speed"].values)


def params(site, **kw):
    q = dict(BASE, a=SITES[site]["a"], rate=SITES[site]["rate"])
    q.update(kw)
    return q


def emissivity(SL, eps_h, k=None):
    """Linear mixing (k=None) or normalised saturating form."""
    g = SL if k is None else (1 - np.exp(-k * SL)) / (1 - np.exp(-k))
    return EPSC - (EPSC - eps_h) * g


def day_tables(site, q, nmax, fw=1.0, weighted=True, k=None, hrad=0.0):
    """Daily energy e[day, n], coupled AF sum f[day, n] and clean AF sum."""
    d = W[site]
    poa, ta = d["poa"], d["tamb"]
    U = q["U0"] + q["U1"] * fw * d["wind"]
    Tc = ta + poa * (ALPHA - ETA) / U + 273.15
    w = poa / poa.sum() if weighted else np.full(len(poa), 1.0 / len(poa))
    n = np.arange(nmax)
    SL = np.minimum(q["rate"] * n, SLMAX)
    eps = emissivity(SL, q["eps_h"], k)
    dT = ((poa / U)[:, None] * (SL * (q["a"] - ALPHA + ETA))[None, :]
          + (SB * (Tc ** 4 - (ta + 253.15) ** 4) / (U - hrad))[:, None]
          * (EPSC - eps)[None, :])
    Ts = Tc[:, None] + dT
    en = poa[:, None] * (1 - SL)[None, :] * (1 + GAMMA * (Ts - 298.15)) / 1000.0
    c = q["Ea"] / KB_EV
    af = w[:, None] * np.exp(c * (1 / 298.15 - 1 / Ts))
    afc = float(np.sum(w * np.exp(c * (1 / 298.15 - 1 / Tc))))
    nd = len(poa) // 24
    return (en.reshape(nd, 24, nmax).sum(1), af.reshape(nd, 24, nmax).sum(1) / afc)


def cycle_sums(tab, grid):
    """Annual energy and AF ratio for every interval and every start offset."""
    e, f = tab
    nd, day = e.shape[0], np.arange(e.shape[0])
    E = np.full((len(grid), int(grid[-1])), np.nan)
    A = E.copy()
    for i, t in enumerate(grid):
        idx = (day[None, :] + np.arange(t)[:, None]) % t
        E[i, :t] = e[day, idx].sum(1)
        A[i, :t] = f[day, idx].sum(1)
    return E, A


def npv_curves(E, A, grid, q):
    """Phase-averaged NPV (USD/kW) with and without the coupling."""
    y = np.arange(1, LIFE + 1)
    g = (1 + q["esc"]) ** (y - 1) / (1 + q["disc"]) ** y * q["price"]
    ann = np.sum(1 / (1 + q["disc"]) ** y)
    cost = (OPEX + q["cclean"] * 365.0 / grid) * ann + CAPEX

    def pv(R):
        s = np.zeros_like(R)
        for gi in g[::-1]:
            s = s * (1 - R) + gi
        return s
    vt = np.nanmean(E * pv(q["Rbase"] * A), axis=1) - cost
    vb = np.nanmean(E, axis=1) * pv(np.array([q["Rbase"]]))[0] - cost
    return vt, vb


def evaluate(site, q, grid=np.arange(4, 251), **model):
    E, A = cycle_sums(day_tables(site, q, int(grid[-1]), **model), grid)
    vt, vb = npv_curves(E, A, grid, q)
    return summary(vt, vb, grid)


def summary(vt, vb, grid):
    it, ib = int(vt.argmax()), int(vb.argmax())
    loss = float(vt[it] - vt[ib])
    band = grid[vt >= vt[it] - 0.001 * abs(vt[it])]
    return dict(opt=int(grid[it]), blind=int(grid[ib]), loss=loss, npv=float(vt[it]),
                pen=100 * loss / abs(float(vt[it])), band=(int(band[0]), int(band[-1])))
