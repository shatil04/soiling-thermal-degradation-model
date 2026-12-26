"""
Supporting thermal analyses.

  1. Seasonal decomposition of the temperature rise into wind and irradiance
     contributions (Section 3.3, Table 5).
  2. Wind-speed height adjustment from 10 m to module height (Section 2.6).
  3. Bias in using maximum-power reduction as a proxy for optical loss
     (Section 2.2).

Usage:  python supporting_analyses.py [part numbers]
"""

import sys
import numpy as np
import pandas as pd
import tmy_loader as T

SB = 5.670374419e-8
ALPHA, ETA, GAMMA = 0.90, 0.21, -0.0040
U0, U1 = 25.0, 6.84
EPSC, EPSH = 0.89, 0.64

SITES = {
    "Riyadh":  dict(f="riyadh_tmy.csv",  lat=24.71, lon=46.68, rate=0.0045, a=0.40),
    "Jodhpur": dict(f="jodhpur_tmy.csv", lat=26.24, lon=73.02, rate=0.0025, a=0.35),
    "Dhaka":   dict(f="dhaka_tmy.csv",   lat=23.81, lon=90.41, rate=0.0018, a=0.65),
    "Seville": dict(f="seville_tmy.csv", lat=37.39, lon=-5.99, rate=0.0008, a=0.30),
}

W = {}
for k, s in SITES.items():
    df = pd.read_csv("../data/" + s["f"], index_col=0, parse_dates=True)
    poa = T.compute_poa(df, s["lat"], s["lon"])
    W[k] = dict(poa=poa, tamb=df["temp_air"].values, wind=df["wind_speed"].values,
                month=df.index.month.values, lit=poa > 20,
                day=np.arange(len(poa)) // 24)


def dT_series(poa, tamb, wind, SL=0.20, a=0.95, eps_fn=None):
    """Hourly soiling-induced temperature rise, shortwave plus longwave."""
    U = U0 + U1 * wind
    Tc = tamb + poa * (ALPHA - ETA) / U + 273.15
    sw = poa * SL * (a - ALPHA + ETA) / U
    eps = (EPSC - (EPSC - EPSH) * SL) if eps_fn is None else eps_fn(SL)
    lw = (EPSC - eps) * SB * (Tc ** 4 - (tamb + 253.15) ** 4) / U
    return sw + lw


def wavg(x, w, mask):
    return float(np.average(x[mask], weights=w[mask]))


def part1():
    print("=" * 78)
    print("1. SEASONAL DECOMPOSITION - ratio of highest to lowest monthly mean dT")
    print("   (20 % optical loss, a = 0.95)")
    print("=" * 78)
    print(f"{'site':<9}{'both vary':>11}{'wind fixed':>12}{'irr. fixed':>12}"
          f"{'U max/min':>11}{'G max/min':>11}")
    for k, d in W.items():
        lit, mo, poa = d["lit"], d["month"], d["poa"]
        months = range(1, 13)
        full = [wavg(dT_series(poa, d["tamb"], d["wind"]), poa, lit & (mo == m))
                for m in months]
        # wind held at its annual irradiance-weighted mean
        vbar = wavg(d["wind"], poa, lit)
        wf = [wavg(dT_series(poa, d["tamb"], np.full_like(d["wind"], vbar)),
                   poa, lit & (mo == m)) for m in months]
        # sunlit irradiance held at its annual irradiance-weighted mean
        gbar = wavg(poa, poa, lit)
        pc = np.where(lit, gbar, 0.0)
        irf = [wavg(dT_series(pc, d["tamb"], d["wind"]), poa, lit & (mo == m))
               for m in months]
        U = U0 + U1 * d["wind"]
        um = [wavg(U, poa, lit & (mo == m)) for m in months]
        gm = [wavg(poa, poa, lit & (mo == m)) for m in months]
        r = lambda x: max(x) / min(x)
        print(f"{k:<9}{r(full):>11.2f}{r(wf):>12.2f}{r(irf):>12.2f}"
              f"{r(um):>11.2f}{r(gm):>11.2f}")


def part2():
    print("\n" + "=" * 78)
    print("2. WIND-SPEED HEIGHT CORRECTION, 10 m -> 3 m")
    print("=" * 78)
    z0 = 0.03
    f_log = np.log(3.0 / z0) / np.log(10.0 / z0)
    f_pow = (3.0 / 10.0) ** 0.14
    print(f"   neutral log profile (z0 = {z0} m): factor {f_log:.3f}")
    print(f"   power law (exponent 0.14):        factor {f_pow:.3f}")
    f = min(f_log, f_pow)
    print(f"   applying the more severe factor, {f:.2f}:")
    print(f"{'site':<9}{'U_sun 10 m':>12}{'U_sun 3 m':>11}{'dT 10 m':>10}"
          f"{'dT 3 m':>9}{'change':>9}")
    for k, d in W.items():
        lit, poa = d["lit"], d["poa"]
        u10 = wavg(U0 + U1 * d["wind"], poa, lit)
        u3 = wavg(U0 + U1 * f * d["wind"], poa, lit)
        t10 = wavg(dT_series(poa, d["tamb"], d["wind"]), poa, lit)
        t3 = wavg(dT_series(poa, d["tamb"], f * d["wind"]), poa, lit)
        print(f"{k:<9}{u10:>12.1f}{u3:>11.1f}{t10:>9.2f}K{t3:>8.2f}K"
              f"{(t3 / t10 - 1) * 100:>+8.1f}%")


def part3():
    print("\n" + "=" * 78)
    print("3. MAXIMUM-POWER REDUCTION AS A PROXY FOR OPTICAL LOSS")
    print("   dP/P = SL - gamma*dT, so the bias is -gamma*dT")
    print("=" * 78)
    G, SL, tamb = 900.0, 0.20, 30.0
    for label, U in (("indoor rig, still air", 11.6),
                     ("outdoor, 2 m/s", U0 + U1 * 2.0)):
        Tc = tamb + G * (ALPHA - ETA) / U + 273.15
        eps = EPSC - (EPSC - EPSH) * SL
        lw = (EPSC - eps) * SB * (Tc ** 4 - (tamb + 253.15) ** 4) / U
        print(f"   {label} (U = {U:.1f} W/m2K):")
        for name, a in (("reflective, a = 0.30", 0.30),
                        ("near-black, a = 0.95", 0.95)):
            dT = G * SL * (a - ALPHA + ETA) / U + lw
            print(f"      {name}: dT = {dT:+.1f} K, "
                  f"bias = {abs(GAMMA * dT) * 100:.1f} percentage points")


PARTS = {"1": part1, "2": part2, "3": part3}

if __name__ == "__main__":
    for key in (sys.argv[1:] or list(PARTS)):
        PARTS[key]()
