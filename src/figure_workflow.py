"""
Manuscript figure 1: model workflow diagram.

Usage:  python figure_workflow.py
"""

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#898781"
mpl.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURF,
                     "savefig.facecolor": SURF, "text.color": INK})

fig, ax = plt.subplots(figsize=(11.0, 6.2))
ax.set_xlim(-1.5, 120); ax.set_ylim(0, 78); ax.axis("off")
LH = 3.6   # line height

def box(x, y, w, title, lines, edge, fill, fs=8.3):
    h = 8.5 + LH * len(lines)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                                linewidth=1.5, edgecolor=edge, facecolor=fill, zorder=3))
    ax.text(x + w/2, y + h - 3.2, title, ha="center", va="center",
            fontsize=fs + 1.0, fontweight="bold", color=INK, zorder=4)
    for i, ln in enumerate(lines):
        ax.text(x + w/2, y + h - 7.6 - i*LH, ln, ha="center", va="center",
                fontsize=fs, color=INK2, zorder=4)
    return (x, y, w, h)

def arr(p1, p2, color=MUTED, lw=1.7, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=6))

# ---- title -------------------------------------------------------------
ax.text(0, 77, "Model workflow", fontsize=13.5, fontweight="bold", color=INK, va="top")
ax.text(0, 72.5, "Four coupled sub-models evaluated hourly over a 25-year plant life. "
        "The orange path is the feedback tested in this work.",
        fontsize=8.7, color=MUTED, va="top")

TOP = 44.0
inp = box(0,  TOP, 22, "INPUTS",
          ["PVGIS TMY, hourly", "GHI / DNI / DHI", "$T_{amb}$, wind speed",
           "4 climate sites", "deposit: rate, $a$"], BLUE, "#eef5fd")
m1  = box(28, TOP + 4, 20, "M1  OPTICAL",
          ["soiling accumulation", "$\\rightarrow$ optical loss $SL$",
           "calibrated: Shaik (2023)"], AQUA, "#eefaf5")
m2  = box(54, TOP + 4, 20, "M2  THERMAL",
          ["Faiman + dust layer", "shortwave + longwave",
           "$\\rightarrow$ $T_{mod}$, $\\Delta T$"], ORANGE, "#fdf0ea")
out = box(80, TOP, 22, "OUTPUTS",
          ["threshold $a^{*}=\\alpha-\\eta$", "$\\Delta T$ by site & deposit",
           "indoor$\\rightarrow$outdoor factor", "optimal interval, plateau",
           "NPV penalty"], BLUE, "#eef5fd")

MID = 22.0
m4  = box(28, MID, 20, "M4  ECONOMIC",
          ["25-yr LCOE and NPV", "interval optimiser",
           "$\\rightarrow$ $t_{clean}$, penalty"], BLUE, "#eef5fd")
m3  = box(54, MID, 20, "M3  DEGRADATION",
          ["irradiance-weighted", "Arrhenius on $T_{mod}$",
           "$\\rightarrow$ rate $R$"], YELLOW, "#fdf6e6")
val = box(80, MID, 22, "CONSISTENCY CHECK",
          ["Cairo field data (2023)", "$\\Delta T$ vs 4 loadings",
           "IR emissivity error"], AQUA, "#eefaf5")

sens = box(28, 1.5, 46, "SENSITIVITY  AND  PARAMETER SEARCH",
           ["11 parameters swept individually, set to one adverse combination,",
            "then searched together  •  wind at 10 m and module height",
            "all results averaged over cleaning-cycle start offsets"], GREY, "#f4f4f1")

# ---- flow --------------------------------------------------------------
arr((22, TOP + 11), (27.6, TOP + 11))            # inputs -> M1
arr((48, TOP + 13), (53.6, TOP + 13))            # M1 -> M2
arr((74, TOP + 13), (79.6, TOP + 11))            # M2 -> outputs
arr((64, TOP + 4), (64, MID + 19.6))             # M2 -> M3
arr((53.6, MID + 9), (48.4, MID + 9))            # M3 -> M4
arr((74, MID + 9), (79.6, MID + 9))              # M3 -> validation
arr((36, 20.8), (36, 21.8), color=GREY, ls=(0, (4, 3)), lw=1.4)   # sensitivity -> M4

# ---- the coupling ------------------------------------------------------
CY = 14.0
ax.add_patch(FancyArrowPatch((28, MID + 9), (23, MID + 9), arrowstyle="-",
                             mutation_scale=14, linewidth=2.3, color=ORANGE, zorder=6))
ax.add_patch(FancyArrowPatch((23, MID + 9), (23, TOP + 11), arrowstyle="-",
                             mutation_scale=14, linewidth=2.3, color=ORANGE, zorder=6))
arr((23, TOP + 11), (27.6, TOP + 8.0), color=ORANGE, lw=2.3, rad=-0.30)
ax.text(24.6, 33.0, "THE COUPLING", fontsize=9.0, color=ORANGE, fontweight="bold",
        rotation=90, ha="center", va="center", zorder=7)
ax.text(97.0, 9.0, "the cleaning interval sets the soiling level,\n"
        "which sets $T_{mod}$, which sets the degradation rate",
        fontsize=8.2, color=ORANGE, ha="center", va="center", zorder=7)

plt.tight_layout()
fig.savefig("../figures/Fig1_workflow.png", dpi=300, bbox_inches="tight")
fig.savefig("../figures/Fig1_workflow.pdf", bbox_inches="tight")
print("ok")
