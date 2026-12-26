"""
Main results: four sites on hourly TMY.

Reproduces the site summary, the temperature-rise decomposition by deposit
absorptance, the Arrhenius multipliers and the field-equivalent temperature
rise for a laboratory-measured deposit. Economic results are in
economic_results.py.

Usage:  python results_main.py
"""

import numpy as np
import pandas as pd
import tmy_loader as T

SB = 5.670374419e-8
KB_EV = 8.617333262e-5
ALPHA_MOD, ETA, GAMMA_P = 0.90, 0.21, -0.0040
U0, U1 = 25.0, 6.84
EA, R_BASE, LIFE = 0.90, 0.0055, 25
EPS_CLEAN, EPS_HEAVY = 0.89, 0.64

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
    W[k] = dict(poa=poa, ghi=float(df["ghi"].sum()) / 1000.0,
                tamb=df["temp_air"].values, wind=df["wind_speed"].values,
                U=U0 + U1 * df["wind_speed"].values)
    W[k]["lit"] = poa > 20
    W[k]["Tc"] = W[k]["tamb"] + poa * (ALPHA_MOD - ETA) / W[k]["U"] + 273.15


def wavg(k, x):
    d = W[k]
    return float(np.average(x[d["lit"]], weights=d["poa"][d["lit"]]))


def dT(k, SL, a):
    d = W[k]
    sw = d["poa"] * SL * (a - ALPHA_MOD + ETA) / d["U"]
    eps = EPS_CLEAN - (EPS_CLEAN - EPS_HEAVY) * SL
    lw = (EPS_CLEAN - eps) * SB * (d["Tc"] ** 4 - (d["tamb"] + 253.15) ** 4) / d["U"]
    return wavg(k, sw), wavg(k, lw)


print("=" * 94)
print("SITE SUMMARY — real PVGIS TMY")
print("=" * 94)
print(f"{'site':<10}{'GHI':>7}{'POA':>7}{'Tair':>7}{'wind_all':>10}"
      f"{'wind_sun':>10}{'U_sun':>8}{'Tmod_sun':>10}")
for k in SITES:
    d = W[k]
    print(f"{k:<10}{d['ghi']:>7.0f}{d['poa'].sum()/1000:>7.0f}"
          f"{d['tamb'].mean():>7.1f}{d['wind'].mean():>10.2f}"
          f"{wavg(k, d['wind']):>10.2f}{wavg(k, d['U']):>8.1f}"
          f"{wavg(k, d['Tc'])-273.15:>10.1f}")

print("\n" + "=" * 94)
print("R1  dT AT 20% OPTICAL LOSS — real TMY  (K)")
print("=" * 94)
print(f"{'site':<10}" + "".join(f"{'a=%.2f' % a:>11}" for a in
                                [0.10, 0.30, 0.50, 0.69, 0.85, 0.95]) + f"{'  LW term':>11}")
for k in SITES:
    cells = []
    for a in [0.10, 0.30, 0.50, 0.69, 0.85, 0.95]:
        sw, lw = dT(k, 0.20, a)
        cells.append(f"{sw+lw:+.3f}")
    print(f"{k:<10}" + "".join(f"{c:>11}" for c in cells)
          + f"{dT(k, 0.20, 0.69)[1]:>11.3f}")
print("\n  break-even absorptance = alpha_mod - eta = "
      f"{ALPHA_MOD-ETA:.2f}; shortwave is exactly 0 there at every site.")

print("\n" + "=" * 94)
print("ANCHOR — Chiteka deposit (a=0.98) at 14.1% loss, per site")
print("=" * 94)
print(f"{'site':<10}{'outdoor dT':>12}{'ratio vs 4.52 K indoor':>26}")
for k in SITES:
    sw, lw = dT(k, 0.141, 0.98)
    print(f"{k:<10}{sw+lw:>11.2f} K{4.52/(sw+lw):>25.1f}x")

print("\n" + "=" * 94)
print("ARRHENIUS LEVERAGE - degradation-rate multiplier at the Riyadh")
print("irradiance-weighted mean module temperature")
print("=" * 94)
T_ref = wavg("Riyadh", W["Riyadh"]["Tc"])
print(f"  reference module temperature {T_ref - 273.15:.1f} C")
print(f"{'dT':>6}" + "".join(f"{'Ea=%.1f eV' % e:>13}" for e in (0.7, 0.9, 1.1)))
for d_ in (1, 3, 5, 10):
    m = [np.exp((e / KB_EV) * (1 / T_ref - 1 / (T_ref + d_))) for e in (0.7, 0.9, 1.1)]
    print(f"{'+%d K' % d_:>6}" + "".join(f"{'x%.3f' % v:>13}" for v in m))
