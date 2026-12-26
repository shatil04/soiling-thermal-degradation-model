"""
Manuscript figure 4: (a) monthly mean soiling-induced temperature rise at
20 % optical loss for a near-black deposit at the four sites; (b) dependence of
the break-even absorptance on module conversion efficiency.

Usage:  python figure_seasonal_technology.py
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import tmy_loader as T

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.8,
})

SB = 5.670374419e-8
ALPHA, ETA = 0.90, 0.21
U0, U1 = 25.0, 6.84
EPSC, EPSH = 0.89, 0.64
SITES = {"Riyadh": (24.71, 46.68), "Jodhpur": (26.24, 73.02),
         "Dhaka": (23.81, 90.41), "Seville": (37.39, -5.99)}

monthly = {}
for k, (la, lo) in SITES.items():
    df = pd.read_csv(f"../data/{k.lower()}_tmy.csv", index_col=0, parse_dates=True)
    poa = T.compute_poa(df, la, lo)
    tamb, wind = df["temp_air"].values, df["wind_speed"].values
    mo, lit = df.index.month.values, poa > 20
    U = U0 + U1 * wind
    Tc = tamb + poa * (ALPHA - ETA) / U + 273.15
    SL, a = 0.20, 0.95
    eps = EPSC - (EPSC - EPSH) * SL
    dT = poa * SL * (a - ALPHA + ETA) / U + \
        (EPSC - eps) * SB * (Tc ** 4 - (tamb + 253.15) ** 4) / U
    monthly[k] = [float(np.average(dT[lit & (mo == m)], weights=poa[lit & (mo == m)]))
                  for m in range(1, 13)]

fig, (axa, axb) = plt.subplots(1, 2, figsize=(8.6, 3.4),
                               gridspec_kw=dict(width_ratios=[1.15, 1]))
x = np.arange(1, 13)
nudge = {"Riyadh": 0, "Jodhpur": -5, "Dhaka": 5, "Seville": 0}
for (k, v), c in zip(monthly.items(), SERIES):
    axa.plot(x, v, color=c, marker="o", ms=3.5)
    axa.annotate(k, (12, v[-1]), xytext=(5, nudge[k]), textcoords="offset points",
                 va="center", fontsize=7.8, color=INK2)
axa.set_xticks(x)
axa.set_xticklabels(list("JFMAMJJASOND"))
axa.set_xlim(0.6, 13.6)
axa.set_ylim(0.4, 1.65)
axa.set_xlabel("month")
axa.set_ylabel(r"$\Delta T$ at 20% loss, $a = 0.95$ (K)")
axa.set_title("(a)  Seasonal variation exceeds site-to-site variation",
              loc="left", fontsize=9.5, color=INK)

TECH = [("Thin film", 0.12), ("Multi-Si", 0.17), ("Mono PERC", 0.21),
        ("Heterojunction", 0.235), ("Tandem", 0.28)]
eta = np.linspace(0.10, 0.30, 50)
axb.plot(eta * 100, ALPHA - eta, color=INK)
offsets = [(9, 2)] * 5
for (name, e), c, off in zip(TECH, SERIES + [SERIES[0]], offsets):
    axb.scatter([e * 100], [ALPHA - e], s=42, color=c, zorder=4)
    axb.annotate(f"{name}\n$a^*$={ALPHA - e:.2f}", (e * 100, ALPHA - e),
                 xytext=off, textcoords="offset points", fontsize=7.4,
                 color=INK2, ha="left", va="bottom")
axb.set_xlabel(r"Module conversion efficiency $\eta$ (%)")
axb.set_ylabel(r"Shortwave threshold $a^{*}$")
axb.set_title("(b)  Higher-efficiency modules heat more readily",
              loc="left", fontsize=9.5, color=INK)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"../figures/Fig4_seasonal_technology.{ext}", dpi=300, bbox_inches="tight")
print("  Fig4_seasonal_technology.png / .pdf")
