"""
Optical calibration of deposit types.

Recomputes fractional optical loss against areal loading from published
maximum-power measurements for seven deposit types at five loadings, and fits a
loss-per-loading slope to each. Establishes that optical aggressiveness and
deposit absorptance are independent, near anti-correlated, properties.

Two internal inconsistencies in the source table are reported for the record.

Usage:  python deposit_calibration.py
"""

import numpy as np

AREA = 0.65 * 0.45              # m2
GRAMS = np.array([10, 20, 30, 40, 50])
LOADING = GRAMS / AREA          # g/m2

P_CLEAR = {0: 4.943706, 12.91: 3.784455}

# Pmax (W) from Table 4, by deposit and loading, for each tilt angle
PMAX = {
    "Black soil":      {0: [4.322718, 3.706425, 3.259920, 2.702150, 2.259980],
                        12.91: [3.331194, 2.716600, 2.431935, 2.150160, 1.983283]},
    "Red soil":        {0: [4.118250, 3.413813, 3.051840, 2.418930, 2.015775],
                        12.91: [3.051840, 2.457945, 2.184840, 1.901620, 1.603950]},
    "Desert soil":     {0: [3.924620, 3.468000, 2.745500, 2.580770, 2.138600],
                        12.91: [3.051840, 2.608225, 2.173280, 1.881390, 1.728220]},
    "Alluvial soil":   {0: [4.649288, 4.649288, 4.462160, 4.183275, 4.161600],
                        12.91: [3.486063, 3.486063, 3.486063, 3.329280, 3.311940]},
    "Coal dust":       {0: [4.753328, 4.667350, 4.506233, 4.323440, 4.300320],
                        12.91: [3.569150, 3.550365, 3.550365, 3.341583, 3.341563]},
    "Laterite soil":   {0: [4.345115, 3.587935, 2.309110, 2.309110, 2.138600],
                        12.91: [3.207178, 2.745500, 2.309110, 1.891505, 1.851045]},
    "Bird droppings":  {0: [3.431875, 2.594498, 1.709435, 1.406708, 0.632188],
                        12.91: [2.296828, 1.728220, 1.351075, 1.007888, 0.361250]},
}

# Visual appearance from Fig. 3a -> expected solar absorptance of the layer.
# (qualitative; the paper does not measure optical constants)
APPEARANCE = {
    "Black soil": "dark olive/black  -> high absorptance",
    "Red soil": "red iron-oxide     -> moderate-high",
    "Desert soil": "light tan/yellow -> low (reflective)",
    "Alluvial soil": "light brown     -> low-moderate",
    "Coal dust": "black              -> very high",
    "Laterite soil": "rusty yellow    -> moderate",
    "Bird droppings": "white/cream    -> very low (reflective)",
}

# Efficiency losses stated in the running text at 50 g, 0 deg tilt
TEXT_CLAIMS_50G = {
    "Black soil": 54.2, "Red soil": 55.74, "Desert soil": 57.0,
    "Alluvial soil": 55.49, "Coal dust": 10.47, "Laterite soil": 55.49,
    "Bird droppings": 86.53,
}


def loss(deposit, tilt):
    p = np.array(PMAX[deposit][tilt])
    return (P_CLEAR[tilt] - p) / P_CLEAR[tilt] * 100.0


if __name__ == "__main__":
    print("=" * 88)
    print("OPTICAL LOSS vs AREAL LOADING  —  Shaik et al. 2023, Table 4, 0 deg tilt")
    print("=" * 88)
    print(f"{'Deposit':<16}" + "".join(f"{l:>9.0f}" for l in LOADING)
          + f"{'  slope':>10}{'  text@50g':>11}{'  calc@50g':>11}")
    print(f"{'  (g/m2) ->':<16}" + "".join(f"{'':>9}" for _ in LOADING))
    disc = []
    for dep in PMAX:
        L = loss(dep, 0)
        # linear fit through origin over the measured range
        slope = float(np.sum(LOADING * L) / np.sum(LOADING ** 2))
        flag = ""
        d = abs(L[-1] - TEXT_CLAIMS_50G[dep])
        if d > 5:
            flag = "  <-- MISMATCH"
            disc.append((dep, TEXT_CLAIMS_50G[dep], L[-1]))
        print(f"{dep:<16}" + "".join(f"{v:>9.1f}" for v in L)
              + f"{slope:>10.4f}{TEXT_CLAIMS_50G[dep]:>11.2f}{L[-1]:>11.2f}{flag}")

    print("\nslope = %% optical loss per g/m2 (linear fit through origin)")

    print("\n" + "=" * 88)
    print("INTERNAL INCONSISTENCIES FOUND IN THE PAPER")
    print("=" * 88)
    for dep, stated, calc in disc:
        print(f"  {dep}: running text states {stated:.2f}% loss at 50 g, "
              f"but Table 4 Pmax gives {calc:.2f}%")
    print("\n  Also note: Alluvial soil Pmax is IDENTICAL at 10 g and 20 g "
          "(4.649288 W) at 0 deg,")
    print("  and identical at 10/20/30 g (3.486063 W) at 12.91 deg — "
          "duplicated table entries.")
    print("  Laterite soil Pmax is identical at 30 g and 40 g (2.309110 W) "
          "at 0 deg.")

    print("\n" + "=" * 88)
    print("RANKING BY OPTICAL AGGRESSIVENESS (loss per g/m2) vs APPEARANCE")
    print("=" * 88)
    ranked = sorted(PMAX, key=lambda d: np.sum(LOADING * loss(d, 0))
                    / np.sum(LOADING ** 2), reverse=True)
    for dep in ranked:
        L = loss(dep, 0)
        s = float(np.sum(LOADING * L) / np.sum(LOADING ** 2))
        print(f"  {s:>7.4f} %/(g/m2)  {dep:<16} {APPEARANCE[dep]}")

    print("\n" + "=" * 88)
    print("CONVERSION FROM LOADING TO DAILY OPTICAL-LOSS RATE")
    print("=" * 88)
    print("The model parameterises soiling as a daily optical-loss rate.")
    print("Shaik et al. (2023) give loss against loading, so a deposition rate (g/m2/day) is")
    print("needed to convert. Typical arid-site deposition ~0.2-1.0 g/m2/day:")
    for dep in ["Black soil", "Desert soil", "Coal dust", "Bird droppings"]:
        s = float(np.sum(LOADING * loss(dep, 0)) / np.sum(LOADING ** 2))
        for dep_rate in [0.2, 0.5, 1.0]:
            print(f"  {dep:<16} at {dep_rate:.1f} g/m2/day -> "
                  f"{s*dep_rate/100:.5f} /day optical loss "
                  f"({s*dep_rate:.3f} %/day)")
        print()
