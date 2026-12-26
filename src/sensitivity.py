"""
One-at-a-time parameter sensitivity at Riyadh (Table 13, Figure 7).

Each parameter takes nine equally spaced values over its range, plus its
baseline value, with the others at baseline. Results are averaged over all
cleaning-cycle start offsets and given for wind speed at 10 m and adjusted to
3 m. Writes output/sensitivity.json for figures_main.py.

Usage:  python sensitivity.py
"""

import json
import numpy as np
from coupled_model import F3M, RANGES, evaluate, params

LABEL = dict(Ea="activation energy", Rbase="baseline degradation",
             U0="still-air heat loss $U_0$", U1="wind coefficient $U_1$",
             eps_h="soiled emissivity", disc="discount rate", cclean="cleaning cost",
             price="electricity price", esc="price escalation",
             a="deposit absorptance", rate="soiling rate")
SITE = "Riyadh"

out = {}
for key, fw in (("base10", 1.0), ("base3", F3M)):
    out[key] = evaluate(SITE, params(SITE), fw=fw)["pen"]
rows = []
for k, (lo, hi) in RANGES.items():
    r = dict(label=LABEL[k])
    for key, base, fw in (("w10", "base10", 1.0), ("w3", "base3", F3M)):
        v = [evaluate(SITE, params(SITE, **{k: float(x)}), fw=fw)["pen"]
             for x in np.linspace(lo, hi, 9)] + [out[base]]
        r[key] = [min(v), max(v)]
    rows.append(r)
rows.sort(key=lambda r: -r["w10"][1])
out["rows"] = rows
print(f"baseline penalty: {out['base10']:.4f} % (10 m wind), {out['base3']:.4f} % (3 m wind)")
print(f"{'parameter':<30}{'10 m: min':>12}{'max':>9}{'3 m: min':>12}{'max':>9}")
for r in rows:
    print(f"{r['label']:<30}{r['w10'][0]:>12.4f}{r['w10'][1]:>9.4f}{r['w3'][0]:>12.4f}{r['w3'][1]:>9.4f}")
json.dump(out, open("../output/sensitivity.json", "w"), indent=1)
