"""
Manuscript figures 2, 3, 5, 6 and 7.

Run sensitivity.py first: figure 7 reads output/sensitivity.json.

Usage:  python figures_main.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import tmy_loader as T
import coupled_model as M

# ---- palette -------------------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, RED, NEUTRAL = "#2a78d6", "#d03b3b", "#f0efec"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.8,
})

SB, KB_EV = 5.670374419e-8, 8.617333262e-5
ALPHA, ETA, GAMMA = 0.90, 0.21, -0.0040
U0, U1, EA, RBASE, LIFE = 25.0, 6.84, 0.90, 0.0055, 25
EPSC, EPSH = 0.89, 0.64
CAPEX, OPEX, CCLEAN, DISC = 700.0, 12.0, 0.55, 0.07
BREAKEVEN = ALPHA - ETA

SITES = {"Riyadh": (24.71, 46.68, 0.0045, 0.40),
         "Jodhpur": (26.24, 73.02, 0.0025, 0.35),
         "Dhaka": (23.81, 90.41, 0.0018, 0.65),
         "Seville": (37.39, -5.99, 0.0008, 0.30)}
W = {}
for k, (la, lo, rate, a) in SITES.items():
    df = pd.read_csv(f"../data/{k.lower()}_tmy.csv", index_col=0, parse_dates=True)
    poa = T.compute_poa(df, la, lo)
    U = U0 + U1 * df["wind_speed"].values
    tamb = df["temp_air"].values
    W[k] = dict(poa=poa, tamb=tamb, U=U, lit=poa > 20, rate=rate, a=a,
                Tc=tamb + poa * (ALPHA - ETA) / U + 273.15)


def dT(k, SL, a):
    d = W[k]
    sw = d["poa"] * SL * (a - ALPHA + ETA) / d["U"]
    eps = EPSC - (EPSC - EPSH) * SL
    lw = (EPSC - eps) * SB * (d["Tc"] ** 4 - (d["tamb"] + 253.15) ** 4) / d["U"]
    w = d["poa"][d["lit"]]
    return float(np.average((sw + lw)[d["lit"]], weights=w))


def npv(k, interval, a=None, rate=None, couple=True):
    d = W[k]
    a = d["a"] if a is None else a
    rate = d["rate"] if rate is None else rate
    soil = np.clip(rate * ((np.arange(len(d["poa"])) // 24) % interval), 0, 0.45)
    sw = d["poa"] * soil * (a - ALPHA + ETA) / d["U"]
    eps = EPSC - (EPSC - EPSH) * soil
    lw = (EPSC - eps) * SB * (d["Tc"] ** 4 - (d["tamb"] + 253.15) ** 4) / d["U"]
    Ts = d["Tc"] + sw + lw
    if couple:
        wgt = d["poa"] / d["poa"].sum()
        af = lambda Tm: float(np.sum(wgt * np.exp((EA / KB_EV) * (1/298.15 - 1/Tm))))
        deg = RBASE * af(Ts) / af(d["Tc"])
    else:
        deg = RBASE
    annual = float(np.sum(d["poa"] * (1 - soil) * (1 + GAMMA * (Ts - 298.15))) / 1000)
    yrs = np.arange(1, LIFE + 1)
    E = annual * (1 - deg) ** (yrs - 1)
    dsc = (1 + DISC) ** yrs
    cost = OPEX + CCLEAN * (365.0 / interval)
    return np.sum((E * 0.055 * 1.02 ** (yrs - 1) - cost) / dsc) - CAPEX


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"../figures/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


# ===================================================================== FIG 2
fig, ax = plt.subplots(figsize=(5.4, 3.8))
SL = np.linspace(0, 0.45, 120)
afracs = [0.10, 0.30, 0.50, 0.69, 0.85, 0.95]
A_NET = 0.626                          # net zero crossing, Riyadh
ax.plot(SL * 100, [dT("Riyadh", s, A_NET) for s in SL], color=INK,
        ls=(0, (4, 3)), lw=1.2, zorder=4)
ax.annotate("a = 0.63  (net threshold)", (45, 0), xytext=(4, -3),
            textcoords="offset points", va="center", fontsize=7.5, color=INK)
for i, a in enumerate(afracs):
    y = [dT("Riyadh", s, a) for s in SL]
    ax.plot(SL * 100, y, color=SERIES[i], zorder=3)
    lbl = f"a = {a:.2f}" + ("  (shortwave threshold)" if abs(a - BREAKEVEN) < 1e-9 else "")
    ax.annotate(lbl, (SL[-1] * 100, y[-1]), xytext=(4, 4 if abs(a - BREAKEVEN) < 1e-9 else 0),
                textcoords="offset points", va="center", fontsize=7.5,
                color=INK2)
ax.axhline(0, color=AXIS, lw=1.0, zorder=2)
ax.set_xlim(0, 68)
ax.set_xlabel("Optical loss from soiling (%)")
ax.set_ylabel("Module temperature rise ΔT (K)")
ax.set_title("The sign of the net temperature change follows deposit absorptance",
             color=INK, fontsize=9.5, loc="left", pad=10)
ax.text(1.0, 1.95, "above the net threshold, a ≈ 0.63,\nsoiling HEATS the module",
        color=MUTED, fontsize=7.5, style="italic", va="top")
ax.text(1.0, -3.1, "below it, soiling COOLS the module",
        color=MUTED, fontsize=7.5, style="italic")
save(fig, "Fig2_breakeven")

# ===================================================================== FIG 2
fig, ax = plt.subplots(figsize=(5.2, 3.8))
aa = np.linspace(0.05, 1.0, 60)
ss = np.linspace(0.01, 0.45, 60)
Z = np.array([[dT("Riyadh", s, a) for a in aa] for s in ss])
cmap = LinearSegmentedColormap.from_list("div", [BLUE, NEUTRAL, RED])
lim = np.abs(Z).max()
im = ax.pcolormesh(aa, ss * 100, Z, cmap=cmap,
                   norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                   shading="gouraud")
cs = ax.contour(aa, ss * 100, Z, levels=[0], colors=[INK], linewidths=1.6)
ax.axvline(BREAKEVEN, color=INK, lw=1.0, ls=(0, (4, 3)))
ax.annotate("net threshold\na ≈ 0.63\n(shortwave + longwave)", (0.60, 38), xytext=(-6, 0),
            textcoords="offset points", ha="right", va="center",
            fontsize=7.2, color=INK)
ax.annotate("shortwave\nthreshold\na = 0.69", (BREAKEVEN, 8), xytext=(7, 0),
            textcoords="offset points", ha="left", va="center",
            fontsize=7.2, color=INK2)
cb = fig.colorbar(im, ax=ax, pad=0.02)
cb.set_label("ΔT (K)", color=INK2, fontsize=8)
cb.outline.set_edgecolor(AXIS)
ax.set_xlabel("Deposit absorptance  a")
ax.set_ylabel("Optical loss from soiling (%)")
ax.set_title("Sign of the thermal effect is set by absorptance, not climate",
             color=INK, fontsize=9.5, loc="left", pad=20)
ax.text(0.0, 1.02, "the positive longwave term moves the net "
        "threshold below the shortwave one",
        transform=ax.transAxes, fontsize=7.2, color=MUTED)
ax.grid(False)
save(fig, "Fig3_signmap")

# ===================================================================== FIG 3
fig, ax = plt.subplots(figsize=(5.8, 3.25))
band_lo, band_hi = 0.80, 1.03          # model, field conditions, a=0.95-0.98
ax.axvspan(band_lo, band_hi, color=SERIES[0], alpha=0.12, lw=0, zorder=1)
ax.annotate("model,\nfield conditions", ((band_lo+band_hi)/2, -0.70),
            ha="center", va="center", fontsize=7.2, color=INK2)

rows = [
    ("Chiteka & Enweremadu (2026)", "indoor simulator", 4.52, 0.80),
    ("Abd El-wahhab et al. (2023)", "outdoor, 4.0 m s$^{-1}$", 4.00, None),
    ("Ismaeel et al. (2025)",       "outdoor", 1.20, None),
]
y = np.arange(len(rows))[::-1]
for i, (name, cond, rep, corr) in enumerate(rows):
    if corr is not None:
        ax.annotate("", xy=(corr, y[i]), xytext=(rep, y[i]),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3,
                                    shrinkA=6, shrinkB=6))
        ax.scatter([corr], [y[i]], s=52, color=SERIES[0], zorder=4)
        ax.annotate(f"{corr:.2f} K", (corr, y[i]), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=7.5, color=INK2)
    ax.scatter([rep], [y[i]], s=52, color=SERIES[1], zorder=4)
    ax.annotate(f"{rep:.2f} K", (rep, y[i]), xytext=(9, 0),
                textcoords="offset points", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(y)
ax.set_yticklabels([f"{n}\n{c}" for n, c, _, _ in rows], fontsize=7.3, color=INK2)
ax.scatter([], [], s=52, color=SERIES[1], label="as reported")
ax.scatter([], [], s=52, color=SERIES[0], label="corrected to field conditions")
ax.legend(loc="lower right", fontsize=7.3, labelcolor=INK2)
ax.set_xlabel("Soiling-induced ΔT (K)")
ax.set_xlim(0, 5.4)
ax.set_ylim(-1.05, 2.5)
ax.set_title("Corrected indoor $\\Delta T$ lands in the model band",
             color=INK, fontsize=9.5, loc="left", pad=30)
ax.text(0.0, 1.085, "The 4.00 K outdoor value is a back-surface thermocouple mean across five separate",
        transform=ax.transAxes, fontsize=7.0, color=MUTED, va="bottom")
ax.text(0.0, 1.028, "modules with no matched baseline; the same study's front surface read 6-8 K cooler.",
        transform=ax.transAxes, fontsize=7.0, color=MUTED, va="bottom")
ax.grid(axis="y", visible=False)
save(fig, "Fig5_correction")

# ===================================================================== FIG 6
grid = np.arange(4, 251)
fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.9), sharey=True)
for ax, k in zip(axes, M.SITES):
    q = M.params(k)
    vt, vb = M.npv_curves(*M.cycle_sums(M.day_tables(k, q, 250), grid), grid, q)
    r = M.summary(vt, vb, grid)
    short = (vt.max() - vt) / abs(vt.max()) * 100
    ax.axhspan(0, 0.1, color=SERIES[0], alpha=0.12, lw=0, zorder=1)
    ax.plot(grid, short, color=SERIES[0], zorder=3)
    ax.scatter([r["opt"]], [0], s=70, color=SERIES[0], zorder=5)
    ax.scatter([r["blind"]], [r["pen"]], s=26, color=SERIES[1], marker="D", zorder=6)
    ax.set_ylim(-0.015, 0.42)
    ax.set_xlim(max(0, r["opt"] - 28), r["opt"] + 28)
    ax.set_title(k, color=INK, fontsize=9, loc="left", pad=34)
    ax.set_xlabel("cleaning interval (d)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.annotate(f"{r['band'][0]}–{r['band'][1]} d within 0.1%\noptimum {r['opt']} d, "
                f"uncoupled {r['blind']} d\npenalty {r['pen']:.4f}%",
                (0.0, 1.02), xycoords="axes fraction", ha="left", va="bottom",
                fontsize=6.6, color=INK2, linespacing=1.35)
axes[0].set_ylabel("NPV shortfall from optimum (%)", fontsize=8)
axes[0].scatter([], [], s=46, color=SERIES[0], label="optimum (coupling included)")
axes[0].scatter([], [], s=46, color=SERIES[1], marker="D",
                label="interval chosen without the coupling")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7.2, loc="lower center", ncol=2, labelcolor=INK2,
           bbox_to_anchor=(0.5, -0.14))
fig.suptitle("The NPV objective is flat near its optimum at every site",
             color=INK, fontsize=9.5, x=0.005, ha="left", y=1.17)
save(fig, "Fig6_plateau")

# ===================================================================== FIG 7
S = json.load(open("../output/sensitivity.json"))
rows = S["rows"][::-1]
fig, ax = plt.subplots(figsize=(6.0, 4.1))
for i, r in enumerate(rows):
    for key, dy, c in (("w10", 0.16, BLUE), ("w3", -0.16, "#eb6834")):
        lo, hi = r[key]
        ax.plot([lo, hi], [i + dy] * 2, color=c, lw=4.5, solid_capstyle="butt", zorder=3)
        ax.annotate(f"{hi:.4f}", (hi, i + dy), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=6.4, color=INK2)
for key, c in (("base10", BLUE), ("base3", "#eb6834")):
    ax.axvline(S[key], color=c, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["label"] for r in rows], fontsize=7.5, color=INK2)
ax.plot([], [], color=BLUE, lw=4.5, label="wind at 10 m")
ax.plot([], [], color="#eb6834", lw=4.5, label="wind adjusted to 3 m")
ax.legend(fontsize=7.5, loc="lower right", labelcolor=INK2)
ax.set_xlim(-0.0006, 0.038)
ax.set_xlabel("NPV penalty of ignoring the coupling (%)")
ax.set_title("Range of the penalty as each parameter is swept",
             color=INK, fontsize=9.5, loc="left", pad=10)
ax.grid(axis="y", visible=False)
save(fig, "Fig7_sensitivity")

print("\nAll figures written.")
