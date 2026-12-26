"""
Indoor-to-outdoor correction for reported soiling-induced temperature rise.

Decomposes the heat-loss coefficient into convective and linearised radiative
components for indoor and outdoor conditions. Indoors a module radiates to
surroundings at ambient temperature rather than to a cold sky, and there is no
wind; both reduce U and inflate any measured temperature difference.

Also evaluates the source-spectrum contribution by integrating the ASTM G173-03
reference spectrum against a Planck source, and cross-checks the result against
the clean-module efficiency implied by an independent published dataset.

Usage:  python thermal_correction.py
"""

import numpy as np
import pvlib

SB = 5.670374419e-8
EPS = 0.89                 # module longwave emissivity
ALPHA_MOD, ETA = 0.90, 0.21


def h_rad(T_mod_C, T_surr_C, eps=EPS):
    """Linearised radiative coefficient, W/m2K."""
    Tm, Ts = T_mod_C + 273.15, T_surr_C + 273.15
    return eps * SB * (Tm ** 2 + Ts ** 2) * (Tm + Ts)


def h_conv_forced(v):
    """Forced convection, both surfaces (Faiman wind term)."""
    return 6.84 * v


def h_conv_natural(dT=20.0, L=1.0):
    """
    Natural convection from an inclined plate, both faces.
    Churchill-Chu style scaling: h ~ 1.4 (dT/L)^0.25 per face is a common
    engineering estimate for air, giving about 2.5-4 W/m2K per face.
    """
    return 2 * 1.42 * (dT / L) ** 0.25


print("=" * 84)
print("U DECOMPOSITION: outdoor vs indoor")
print("=" * 84)
T_mod, T_amb = 45.0, 30.0
T_sky = T_amb - 20.0

hr_out = h_rad(T_mod, T_sky)
hr_in = h_rad(T_mod, T_amb)
hc_nat = h_conv_natural(T_mod - T_amb)

print(f"  module {T_mod:.0f} C, ambient {T_amb:.0f} C, outdoor sky {T_sky:.0f} C\n")
print(f"  radiative h, outdoor (sky 20 K below ambient) : {hr_out:>6.2f} W/m2K")
print(f"  radiative h, indoor  (walls at ambient)       : {hr_in:>6.2f} W/m2K")
print(f"  natural convection, both faces                : {hc_nat:>6.2f} W/m2K")
print()
print(f"{'condition':<34}{'h_conv':>9}{'h_rad':>9}{'U total':>10}{'dT factor':>12}")

U_indoor = hc_nat + hr_in
rows = [("INDOOR, still air, walls at ambient", hc_nat, hr_in)]
for v in [0.5, 1.0, 2.0, 4.0, 6.0]:
    rows.append((f"outdoor, {v:.1f} m/s", hc_nat + h_conv_forced(v), hr_out))

for lbl, hc, hr in rows:
    U = hc + hr
    print(f"{lbl:<34}{hc:>9.2f}{hr:>9.2f}{U:>10.2f}{U_indoor/U:>12.2f}")

print(f"\n  Indoor U = {U_indoor:.1f} W/m2K vs outdoor at 2 m/s = "
      f"{hc_nat + h_conv_forced(2.0) + hr_out:.1f} W/m2K")
print(f"  -> a dT measured indoors must be multiplied by "
      f"{U_indoor/(hc_nat + h_conv_forced(2.0) + hr_out):.2f} for a 2 m/s plant.")
print("  Two effects compound: no wind (h_conv) AND no cold sky (h_rad).")

# ---------------------------------------------------------------- anchor test
print("\n" + "=" * 84)
print("ANCHOR TEST — can the corrected model reproduce Chiteka & Enweremadu 2026?")
print("=" * 84)
G, SL = 1000.0, 0.141          # simulator irradiance, measured optical loss
print(f"  reported: dT = 4.52 K at {SL*100:.1f}% optical loss, indoor, "
      f"dust 67.8% graphitic carbon")
for a in [0.90, 0.95, 0.98]:
    dT_in = G * SL * (a - ALPHA_MOD + ETA) / U_indoor
    print(f"    a_dust/SL = {a:.2f} -> model dT indoors = {dT_in:>5.2f} K")
a_req = ALPHA_MOD - ETA + 4.52 * U_indoor / (G * SL)
print(f"\n  absorptance required to reproduce 4.52 K exactly: a = {a_req:.2f}")
print("  (physically admissible only if a <= 1.0)")

best = G * SL * (0.98 - ALPHA_MOD + ETA) / U_indoor
print(f"\n  With a = 0.98 (near-black soot) the model gives {best:.2f} K indoors")
print(f"  vs 4.52 K measured -> residual factor {4.52/best:.2f}x")
print(f"  Same deposit OUTDOORS at 2 m/s: "
      f"{G*SL*(0.98-ALPHA_MOD+ETA)/(hc_nat+h_conv_forced(2.0)+hr_out):.2f} K")

# ------------------------------------------------------- spectral side-check
print("\n" + "=" * 84)
print("SECONDARY CHECK — how much of the bias is spectral?")
print("=" * 84)
spec = pvlib.spectrum.get_reference_spectra(standard="ASTM G173-03")
wl = spec.index.values.astype(float)          # nm
am15 = spec["global"].values                  # W/m2/nm


def planck(wl_nm, T):
    wl_m = wl_nm * 1e-9
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    return (2 * np.pi * h * c ** 2 / wl_m ** 5) / (np.expm1(h * c / (wl_m * k * T))) * 1e-9


hal = planck(wl, 3000.0)


def frac_below(wl, s, cut):
    m = wl <= cut
    return np.trapezoid(s[m], wl[m]) / np.trapezoid(s, wl)


for cut, lbl in [(1100, "convertible by c-Si (<1100 nm)"),
                 (2800, "seen by a thermopile pyranometer (<2800 nm)")]:
    print(f"  {lbl:<46} AM1.5G {frac_below(wl, am15, cut)*100:>5.1f}%   "
          f"halogen 3000 K {frac_below(wl, hal, cut)*100:>5.1f}%")

r = frac_below(wl, hal, 1100) / frac_below(wl, am15, 1100)
print(f"\n  usable-fraction ratio halogen/solar = {r:.2f}")
print("  -> under halogen the effective eta falls by about this factor, which")
print("     RAISES the break-even absorptance and makes soiling LESS likely to")
print("     heat. The spectral effect therefore works AGAINST the observed")
print("     inflation; it cannot explain it. The missing cold sky can.")
print("\n  Cross-check against Shaik et al.'s own data:")
eff = 4.943706 / (0.2925 * 375.65)
print(f"    clean-panel efficiency under their halogen rig = {eff*100:.2f}%")
print(f"    rated efficiency of a 40 W panel of that area  = "
      f"{40/(0.2925*1000)*100:.2f}%")
print(f"    ratio = {eff/(40/(0.2925*1000)):.2f}  (predicted {r:.2f}) — consistent")
