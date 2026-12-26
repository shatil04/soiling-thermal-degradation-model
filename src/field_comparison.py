"""
Comparison with published outdoor measurements (Section 3.6, Tables 9 and 10).

This is a consistency check, not a validation: the source study reports summary
ranges rather than raw series, has no matched clean-versus-clean baseline, and
gives no measured deposit absorptance.

Part 1 evaluates the modelled temperature rise at the four dust loadings of
Abd El-wahhab et al. (2023), at that study's reported site wind, across a range
of deposit absorptance.

Part 2 solves the infrared radiance balance for a camera operating at a fixed
clean-glass emissivity setting, for surroundings at ambient and for the
radiative environment seen by a tilted module, and reports the error both in
absolute terms and relative to a clean module read by the same camera.

Usage:  python field_comparison.py
"""

import numpy as np

SB = 5.670374419e-8
ALPHA, ETA = 0.90, 0.21
U0, U1 = 25.0, 6.84
WIND = 4.02                       # site mean wind reported by the source study
U = U0 + U1 * WIND
EPSC, EPSH = 0.89, 0.64
POA_NOON = 900.0                  # clear-sky noon plane-of-array irradiance
T_MOD, T_SKY = 328.15, 288.15     # module 55 C, sky 15 C (ambient 35 C - 20 K)

# Reported power loss at each loading, taken as optical loss. This choice
# maximises the predicted temperature rise.
OPT = {6: 0.06, 12: 0.20, 18: 0.33, 24: 0.45}
ABSORPTANCE = (0.50, 0.60, 0.70, 0.95)

print("=" * 78)
print(f"Part 1 - modelled temperature rise, Cairo site wind {WIND} m/s, "
      f"U = {U:.1f} W/m2K")
print("=" * 78)
print(f"{'g/m2':>6}{'opt.loss':>10}" + "".join(f"{'a=%.2f' % a:>10}"
                                              for a in ABSORPTANCE))
for g, SL in OPT.items():
    eps = EPSC - (EPSC - EPSH) * SL
    lw = (EPSC - eps) * SB * (T_MOD ** 4 - T_SKY ** 4) / U
    cells = [POA_NOON * SL * (a - ALPHA + ETA) / U + lw for a in ABSORPTANCE]
    print(f"{g:>6}{SL * 100:>9.0f}%" + "".join(f"{c:>+9.2f}K" for c in cells))
print("\nReported back-surface rise: 2-6 K.")
print("At the absorptance inferred for arid dust (0.5-0.7) the model predicts")
print("essentially no rise; the reported range is reached only at a = 0.95.")

# ---------------------------------------------------------------- Part 2
T_TRUE = 328.15                   # true module temperature, 55 C
T_AMB = 303.15                    # ambient, 30 C
EPS_SET = 0.95                    # camera emissivity setting


def apparent(eps_true, t_surr, eps_set=EPS_SET, t_true=T_TRUE):
    num = (eps_true * t_true ** 4 + (1 - eps_true) * t_surr ** 4
           - (1 - eps_set) * t_surr ** 4)
    return (num / eps_set) ** 0.25


def tilted_surround(tilt_deg, t_amb=T_AMB):
    f_sky = (1 + np.cos(np.radians(tilt_deg))) / 2
    t_sky, t_gnd = t_amb - 20.0, t_amb + 5.0
    return (f_sky * t_sky ** 4 + (1 - f_sky) * t_gnd ** 4) ** 0.25, f_sky


t_tilt, f30 = tilted_surround(30.0)
print("\n" + "=" * 78)
print("Part 2 - infrared emissivity artefact (camera setting 0.95, "
      "true module 55 C)")
print("=" * 78)
print(f"Tilted module, 30 deg: sky view factor {f30:.3f}, "
      f"effective surround {t_tilt - 273.15:.1f} C")
print(f"{'opt.loss':>9}{'eps_true':>10}{'surround=amb':>14}"
      f"{'tilted':>9}{'rel. to clean':>15}")
clean_err = apparent(EPSC, t_tilt) - T_TRUE
for SL in (0.0, 0.20, 0.33, 0.45):
    e = EPSC - (EPSC - EPSH) * SL
    err_amb = apparent(e, T_AMB) - T_TRUE
    err_tilt = apparent(e, t_tilt) - T_TRUE
    print(f"{SL * 100:>8.0f}%{e:>10.3f}{err_amb:>+13.1f}K{err_tilt:>+8.1f}K"
          f"{err_tilt - clean_err:>+14.1f}K")

print("\nTilt sensitivity of the heaviest-loading error (45 % optical loss):")
e45 = EPSC - (EPSC - EPSH) * 0.45
for tilt in (0, 10, 20, 30, 37):
    ts, _ = tilted_surround(tilt)
    print(f"  tilt {tilt:>2d} deg: {apparent(e45, ts) - T_TRUE:+.1f} K")

print("\nThe soiled-versus-clean comparison reports the relative error, which at")
print("45 % optical loss accounts for roughly half to two-thirds of the 6-8 K")
print("front-surface deficit reported by the source study, not all of it.")
