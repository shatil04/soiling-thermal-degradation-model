"""
Seasonal variation and technology dependence.

Computes monthly mean soiling-induced temperature rise and the corresponding
monthly sunlit-hour mean wind speed at each site, and tabulates the break-even
absorptance as a function of module conversion efficiency.

Usage:  python seasonality_and_technology.py
"""

import numpy as np, pandas as pd, tmy_loader as T
SB=5.670374419e-8; ALPHA,ETA=0.90,0.21; U0,U1=25.0,6.84; EPSC,EPSH=0.89,0.64
SITES={"Riyadh":(24.71,46.68),"Jodhpur":(26.24,73.02),
       "Dhaka":(23.81,90.41),"Seville":(37.39,-5.99)}
W={}
for k,(la,lo) in SITES.items():
    df=pd.read_csv(f"../data/{k.lower()}_tmy.csv",index_col=0,parse_dates=True)
    poa=T.compute_poa(df,la,lo); U=U0+U1*df.wind_speed.values
    W[k]=dict(poa=poa,tamb=df.temp_air.values,U=U,lit=poa>20,wind=df.wind_speed.values,
              Tc=df.temp_air.values+poa*(ALPHA-ETA)/U+273.15,month=df.index.month.values)

def dT_series(k,SL,a):
    d=W[k]
    sw=d["poa"]*SL*(a-ALPHA+ETA)/d["U"]
    eps=EPSC-(EPSC-EPSH)*SL
    lw=(EPSC-eps)*SB*(d["Tc"]**4-(d["tamb"]+253.15)**4)/d["U"]
    return sw+lw

def wavg(k,x,mask=None):
    d=W[k]; m=d["lit"] if mask is None else (d["lit"]&mask)
    return float(np.average(x[m],weights=d["poa"][m]))

print("== EXTENDED dT TABLE: dT (K) vs optical loss, a=0.95 and a=0.30 ==")
print(f"{'site':<9}"+"".join(f"{p:>9}%" for p in [5,10,20,30,45])+"   | a=0.30")
for k in SITES:
    hi=[wavg(k,dT_series(k,p/100,0.95)) for p in [5,10,20,30,45]]
    lo=[wavg(k,dT_series(k,p/100,0.30)) for p in [5,10,20,30,45]]
    print(f"{k:<9}"+"".join(f"{v:>+10.3f}" for v in hi)+"  | "+
          " ".join(f"{v:+.3f}" for v in lo))

print("\n== SEASONALITY: monthly mean dT (K) at 20% loss, a=0.95 ==")
print(f"{'site':<9}"+"".join(f"{m:>6}" for m in range(1,13)))
season={}
for k in SITES:
    s=dT_series(k,0.20,0.95); d=W[k]
    row=[wavg(k,s,d["month"]==m) for m in range(1,13)]
    season[k]=row
    print(f"{k:<9}"+"".join(f"{v:>6.2f}" for v in row))
pd.DataFrame(season,index=range(1,13)).to_csv("../output/seasonality.csv")

print("\n== monthly mean sunlit wind (m/s) ==")
print(f"{'site':<9}"+"".join(f"{m:>6}" for m in range(1,13)))
for k in SITES:
    d=W[k]
    print(f"{k:<9}"+"".join(f"{wavg(k,d['wind'],d['month']==m):>6.2f}" for m in range(1,13)))

print("\n== BREAK-EVEN vs MODULE EFFICIENCY ==")
print(f"{'technology':<34}{'eta':>7}{'a* = alpha-eta':>17}")
for name,eta in [("Thin film (CdTe / a-Si)",0.12),("Multicrystalline silicon",0.17),
                 ("Monocrystalline PERC",0.21),("Heterojunction",0.235),
                 ("Perovskite-silicon tandem",0.28)]:
    print(f"{name:<34}{eta:>7.3f}{ALPHA-eta:>17.3f}")
