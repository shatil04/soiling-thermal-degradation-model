"""
Economic results and the analyses of the longwave channel, net threshold,
coupon method and infrared reading error.

  1  Optimal intervals, plateaus and penalties, all sites; 10 m and 3 m wind
  2  Operator map on Riyadh meteorology; 10 m and 3 m wind
  3  One-at-a-time sensitivity, 10 m and 3 m wind
  4  Adverse combination under alternative model choices
  5  Longwave channel: heat-loss coefficient, night hours, emissivity relation
  6  Net zero crossing of the temperature rise
  7  Array-to-array variation in soiling rate
  8  Resolution of the penalty
  9  Absorptance from coupon reflectance and transmittance: error propagation
 10  Clean-relative infrared reading error versus camera setting
 11  LCOE against NPV as the objective, imposed temperature rise

Usage:  python economic_results.py [part numbers]
"""
import sys
import numpy as np
from coupled_model import *

WIND = (("10 m wind", 1.0), ("3 m wind", F3M))
RATES, AS = (.0005, .001, .002, .004, .008), (.10, .30, .50, .69, .85, .95)


def head(t):
    print("\n" + "=" * 92 + "\n" + t + "\n" + "=" * 92)


def row(name, r):
    print(f"{name:<26} opt {r['opt']:>3} d  blind {r['blind']:>3} d  band {r['band'][0]}-{r['band'][1]}"
          f"  NPV {r['npv']:8.1f}  loss {r['loss']:.4f} USD/kW  penalty {r['pen']:.4f} %")


def part1():
    head("1. OPTIMAL INTERVALS AND PENALTIES")
    for lab, f in WIND:
        print(f"-- {lab} (factor {f:.3f})")
        for s in SITES:
            row(s, evaluate(s, params(s), fw=f))
            row("   a = 0.95", evaluate(s, params(s, a=0.95), fw=f))


def part2():
    head("2. OPERATOR MAP, RIYADH - penalty (%) and loss (USD/kW)")
    for lab, f in WIND:
        m = [[evaluate("Riyadh", params("Riyadh", a=a, rate=r), fw=f) for a in AS] for r in RATES]
        print("--", lab)
        for r, l in zip(RATES, m):
            print(f"{r*100:.2f} %/d " + "".join(f"{x['pen']:9.4f}" for x in l)
                  + "   |" + "".join(f"{x['blind']-x['opt']:+4d}" for x in l))
        print("   max %.4f %%, %.4f USD/kW" % (max(x["pen"] for l in m for x in l),
                                              max(x["loss"] for l in m for x in l)))


def part3():
    head("3. ONE-AT-A-TIME SENSITIVITY - penalty (%) at low / high end; largest over 9 points")
    for site in ("Riyadh", "Dhaka"):
        for lab, f in WIND:
            print(f"-- {site}, {lab}, baseline "
                  f"{evaluate(site, params(site), fw=f)['pen']:.4f}")
            for k, (lo, hi) in RANGES.items():
                v = [evaluate(site, params(site, **{k: float(x)}), fw=f)["pen"]
                     for x in np.linspace(lo, hi, 9)]
                print(f"   {k:<8}{v[0]:9.4f}{v[-1]:9.4f}   min {min(v):.4f}  max {max(v):.4f}")


def part4():
    head("4. ADVERSE COMBINATION UNDER ALTERNATIVE MODEL CHOICES (penalty %, all sites)")
    alt = (("baseline", {}), ("3 m wind", dict(fw=F3M)),
           ("all-hours AF weighting", dict(weighted=False)),
           ("saturating emissivity k=1", dict(k=1.0)),
           ("saturating emissivity k=4", dict(k=4.0)),
           ("longwave over U - 5.5", dict(hrad=5.5)),
           ("3 m, k=4, U - 5.5", dict(fw=F3M, k=4.0, hrad=5.5)))
    for name, m in alt:
        for tag, Q in (("site case", None), ("adverse", ADVERSE)):
            r = [evaluate(s, params(s) if Q is None else dict(Q), **m) for s in SITES]
            print(f"{name:<28}{tag:<10}" + "".join(
                f"{x['pen']:8.4f} ({x['blind']}>{x['opt']})" for x in r))
    for tag, Q in (("site case", None), ("adverse", ADVERSE)):
        r = [evaluate(s, dict(params(s) if Q is None else Q, eps_h=EPSC)) for s in SITES]
        print(f"{'no emissivity change':<28}{tag:<10}" + "".join(
            f"{x['pen']:8.4f} ({x['blind']}>{x['opt']})" for x in r))


def part5():
    head("5. LONGWAVE CHANNEL AT 20 % AND 45 % OPTICAL LOSS")
    for s in SITES:
        d = W[s]; poa, ta = d["poa"], d["tamb"]; lit = poa > 20
        for lab, f in WIND:
            U = 25 + 6.84 * f * d["wind"]
            Tc = ta + poa * (ALPHA - ETA) / U + 273.15
            flux = SB * (Tc ** 4 - (ta + 253.15) ** 4)
            day = lambda x: float(np.average(x[lit], weights=poa[lit]))
            nt = poa <= 0
            o = [f"{s:<8}{lab:<10} U_sun {day(U):.1f}"]
            for SL in (.20, .45):
                de = EPSC - emissivity(SL, .64)
                lw = de * flux / U
                hr = 4 * EPSC * SB * Tc ** 3
                sc = de * flux / (U - hr * de / EPSC)
                o.append(f"SL {SL:.2f}: sun {day(lw):.3f} self-consistent {day(sc):.3f} "
                         f"U-5.5 {day(de*flux/(U-5.5)):.3f} night {lw[nt].mean():.3f}")
                for k in (1., 2., 4.):
                    dk = EPSC - emissivity(SL, .64, k)
                    o.append(f"k={k:.0f} {day(dk*flux/U):.3f}")
            sw = lambda a: day(poa * .2 * (a - .69) / U)
            o.append(f"dT(a=.95,20%) {sw(.95)+day((EPSC-emissivity(.2,.64))*flux/U):.3f}")
            print(" | ".join(o))
    g = np.linspace(0, .45, 46)
    for k in (1., 2., 4.):
        print(f"k = {k:.0f}: max difference in emissivity over 0-0.45 = "
              f"{np.max(np.abs(emissivity(g,.64,k)-emissivity(g,.64))):.3f}, over 0-1 = "
              f"{np.max(np.abs(emissivity(np.linspace(0,1,101),.64,k)-emissivity(np.linspace(0,1,101),.64))):.3f}")


def part6():
    head("6. NET ZERO CROSSING OF THE TEMPERATURE RISE (20 % loss)")
    for s in SITES:
        d = W[s]; poa, ta = d["poa"], d["tamb"]; lit = poa > 20
        out = []
        for lab, f in WIND:
            U = 25 + 6.84 * f * d["wind"]
            Tc = ta + poa * .69 / U + 273.15
            fl = SB * (Tc ** 4 - (ta + 253.15) ** 4)
            av = lambda x: float(np.average(x[lit], weights=poa[lit]))
            for eh in (.55, .64, .75):
                out.append(f"{lab} eps_h {eh}: {.69-av((EPSC-eh)*fl/U)/av(poa/U):.3f}")
            for k in (1., 4.):
                c = (EPSC - emissivity(.2, .64, k)) / .2
                out.append(f"k={k:.0f}: {.69-av(c*fl/U)/av(poa/U):.3f}")
        print(s, "; ".join(out))


def part7():
    head("7. ARRAY-TO-ARRAY VARIATION")
    grid = np.arange(4, 251)
    for lab, f in WIND:
        for s in ("Riyadh", "Dhaka"):
            for n, m in (("uniform", (1.,)), ("halves 0.5/1.5", (.5, 1.5)),
                         ("quarters 0.4-1.6", (.4, .8, 1.2, 1.6))):
                vt = vb = 0
                for x in m:
                    q = params(s, rate=SITES[s]["rate"] * x)
                    a, b = npv_curves(*cycle_sums(day_tables(s, q, 250, fw=f), grid), grid, q)
                    vt, vb = vt + a / len(m), vb + b / len(m)
                row(f"{s} {n} {lab[:4]}", summary(vt, vb, grid))


def part8():
    head("8. NPV STEP BETWEEN ADJACENT INTERVALS AT THE OPTIMUM (% of NPV)")
    grid = np.arange(4, 251)
    for s in SITES:
        q = params(s)
        v, _ = npv_curves(*cycle_sums(day_tables(s, q, 250), grid), grid, q)
        i = v.argmax()
        print(s, grid[i], ["%.1e" % (100 * (v[i] - v[j]) / v[i]) for j in (i - 2, i - 1, i + 1, i + 2)])


def invert_coupon(Rc, Tc, Rs, Ts):
    """Deposit reflectance, transmittance and absorptance per intercepted light
    from clean (c) and soiled (s) coupon readings; deposit on top of glass,
    all reflections between the two included."""
    x = Ts / Tc
    rd = (Rs - x ** 2 * Rc) / (1 - x ** 2 * Rc ** 2)
    td = x * (1 - rd * Rc)
    return rd, td, 1 - rd / (1 - td)


def coupon(a, SL, Rc, Tc):
    """Forward model: soiled-coupon readings for a deposit with given a and SL."""
    rd, td = (1 - a) * SL, 1 - SL
    return rd + td ** 2 * Rc / (1 - rd * Rc), td * Tc / (1 - rd * Rc)


def part9():
    head("9. ABSORPTANCE FROM COUPON R AND T")
    Rc, Tc = .08, .91
    err = max(abs(invert_coupon(Rc, Tc, *coupon(a, SL, Rc, Tc))[2] - a)
              for a in (.1, .3, .69, .95) for SL in (.05, .2, .45))
    print(f"   round trip error {err:.1e}")
    for x in (.8, .6):
        rd, td, a = invert_coupon(Rc, Tc, .14, x * Tc)
        print(f"   R_s = 0.14, T_s/T_c = {x}: r_d {rd:.3f} t_d {td:.3f} a = {a:.2f}")
    for a in (.3, .69, .95):
        Rs, Ts = coupon(a, .2, Rc, Tc)
        S = 1 - Ts / Tc
        print(f"   a = {a}: ignoring the glass {1 - Rs / S:.3f}; single pass "
              f"{1 - (Rs - (1 - S) * Rc) / S:.3f}")
    rng = np.random.default_rng(1)
    n = 200000
    for u in (.005, .01):
        for SL in (.1, .2, .4):
            v = []
            for a in (.3, .69):
                r = (Rc, Tc) + coupon(a, SL, Rc, Tc)
                v.append(np.std(invert_coupon(*[q + rng.normal(0, u, n) for q in r])[2]))
            print(f"   u = {u}, SL = {SL}: standard uncertainty of a = {v[0]:.3f} (a = 0.30), {v[1]:.3f} (a = 0.69)")


def part10():
    head("10. INFRARED READING ERROR RELATIVE TO CLEAN (K), T = 55 C")
    Tt, Ta = 328.15, 303.15
    def app(e, es, Ts):
        return ((e * Tt**4 + (1 - e) * Ts**4 - (1 - es) * Ts**4) / es) ** .25
    for nm, Ts in (("ambient surround", Ta), ("tilted module", 285.05), ("sky -30 K", Ta - 30)):
        for es in (.85, .89, .95, 1.0):
            r = [app(.89 - .25 * SL, es, Ts) - app(.89, es, Ts) for SL in (.2, .33, .45)]
            ab = [app(.89 - .25 * SL, es, Ts) - Tt for SL in (0, .2, .33, .45)]
            print(f"   {nm:<18} setting {es:.2f}: relative "
                  + " ".join(f"{x:+.2f}" for x in r) + "   absolute " + " ".join(f"{x:+.2f}" for x in ab))


def part11():
    head("11. LCOE AGAINST NPV, IMPOSED TEMPERATURE RISE PROPORTIONAL TO OPTICAL LOSS")
    grid, y = np.arange(4, 251), np.arange(1, LIFE + 1)
    for s in SITES:
        q, d = params(s), W[s]
        poa, ta = d["poa"], d["tamb"]
        Tc = ta + poa * .69 / (q["U0"] + q["U1"] * d["wind"]) + 273.15
        SL = np.minimum(q["rate"] * np.arange(250), SLMAX)
        c = q["Ea"] / KB_EV
        w = poa / poa.sum()
        afc = np.sum(w * np.exp(c * (1 / 298.15 - 1 / Tc)))
        dsc = (1 + q["disc"]) ** y
        cost = CAPEX + (OPEX + q["cclean"] * 365 / grid) * np.sum(1 / dsc)
        out = []
        for rise in (1.5, 5.0):
            Ts = Tc[:, None] + rise * SL / .20
            e = (poa[:, None] * (1 - SL) * (1 + GAMMA * (Ts - 298.15)) / 1000).reshape(365, 24, -1).sum(1)
            f = (w[:, None] * np.exp(c * (1 / 298.15 - 1 / Ts))).reshape(365, 24, -1).sum(1) / afc
            E, A = cycle_sums((e, f), grid)
            r = summary(*npv_curves(E, A, grid, q), grid)

            def lcoe(R):
                den = sum((1 - R) ** (k - 1) / dsc[k - 1] for k in y)
                return np.nanmean(cost[:, None] / (E * den), axis=1)
            lt, lb = lcoe(q["Rbase"] * A), lcoe(np.where(np.isnan(A), np.nan, q["Rbase"]))
            i, j = lt.argmin(), lb.argmin()
            out.append(f"{rise} K: LCOE {grid[j]}>{grid[i]} d {100*(lt[j]/lt[i]-1):.4f} %  "
                       f"NPV {r['blind']}>{r['opt']} d {r['pen']:.4f} %")
        print(f"{s:<9}", " | ".join(out))


if __name__ == "__main__":
    for p in sys.argv[1:] or [str(i) for i in range(1, 12)]:
        globals()["part" + p]()
