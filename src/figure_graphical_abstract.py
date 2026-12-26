"""
Graphical abstract.

Three panels: the break-even mechanism, a summary of the four sites, and the
headline economic result.

Usage:  python figure_graphical_abstract.py
"""

import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import tmy_loader as T

SB=5.670374419e-8; ALPHA,ETA=0.90,0.21; U0,U1=25.0,6.84; EPSC,EPSH=0.89,0.64
SURF,INK,INK2,MUTED="#fcfcfb","#0b0b0b","#52514e","#898781"
BLUE,ORANGE,AXIS,GRID="#2a78d6","#eb6834","#c3c2b7","#e1e0d9"
mpl.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":SURF,
  "axes.facecolor":SURF,"savefig.facecolor":SURF,"axes.edgecolor":AXIS,
  "axes.linewidth":0.9,"text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
  "axes.labelcolor":INK2,"axes.spines.top":False,"axes.spines.right":False,
  "axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6})

SITES={"Riyadh":(24.71,46.68),"Jodhpur":(26.24,73.02),
       "Dhaka":(23.81,90.41),"Seville":(37.39,-5.99)}
W={}
for k,(la,lo) in SITES.items():
    df=pd.read_csv(f"../data/{k.lower()}_tmy.csv",index_col=0,parse_dates=True)
    poa=T.compute_poa(df,la,lo); U=U0+U1*df.wind_speed.values; tamb=df.temp_air.values
    W[k]=dict(poa=poa,tamb=tamb,U=U,lit=poa>20,
              Tc=tamb+poa*(ALPHA-ETA)/U+273.15)

def dT(k,SL,a):
    d=W[k]
    sw=d["poa"]*SL*(a-ALPHA+ETA)/d["U"]
    eps=EPSC-(EPSC-EPSH)*SL
    lw=(EPSC-eps)*SB*(d["Tc"]**4-(d["tamb"]+253.15)**4)/d["U"]
    return float(np.average((sw+lw)[d["lit"]],weights=d["poa"][d["lit"]]))

fig=plt.figure(figsize=(13.2,5.0))
gs=fig.add_gridspec(1,3,width_ratios=[1.25,1.05,1.0],wspace=0.42,
                    left=0.055,right=0.985,top=0.735,bottom=0.13)

# ---------- panel A: the mechanism -------------------------------------
axA=fig.add_subplot(gs[0])
aa=np.linspace(0.05,1.0,150)
for k,c,lw in [("Riyadh",INK,2.6),("Jodhpur",MUTED,1.3),
               ("Dhaka",MUTED,1.3),("Seville",MUTED,1.3)]:
    y=np.array([dT(k,0.20,a) for a in aa])
    axA.plot(aa,y,color=c,lw=lw,zorder=3 if k=="Riyadh" else 2)
y=np.array([dT("Riyadh",0.20,a) for a in aa])
axA.fill_between(aa,y,0,where=y>0,color=ORANGE,alpha=0.20,zorder=1)
axA.fill_between(aa,y,0,where=y<0,color=BLUE,alpha=0.20,zorder=1)
axA.axhline(0,color=AXIS,lw=1); axA.axvline(0.69,color=INK,ls=(0,(4,3)),lw=1.3)
axA.annotate("shortwave threshold\n$a^{*}=\\alpha-\\eta=0.69$",(0.69,-1.62),xytext=(7,0),
             textcoords="offset points",fontsize=8.6,color=INK)
axA.scatter([0.626],[0],s=46,color=INK,zorder=6)
axA.annotate("net threshold\n$a\\approx0.63$",(0.626,0),xytext=(-10,10),textcoords="offset points",ha="right",fontsize=8.6,color=INK)
axA.text(0.90,0.22,"HEATS",fontsize=12.5,color="#b0431c",fontweight="bold",ha="center")
axA.text(0.22,-0.55,"COOLS",fontsize=12.5,color="#1c56a0",fontweight="bold",ha="center")
axA.set_xlabel("Deposit solar absorptance  $a$",fontsize=10)
axA.set_ylabel("$\\Delta T$ at 20% optical loss (K)",fontsize=10)
axA.set_title("Deposit absorptance sets whether\nsoiling heats or cools",
              fontsize=11.5,loc="left",color=INK,pad=9)
axA.set_ylim(-2.55,1.75)
axA.tick_params(labelsize=9)
axA.text(0.055,-2.35,"four climates, near-identical curves",fontsize=8.2,
         color=MUTED,style="italic")

# ---------- panel B: the data table ------------------------------------
axB=fig.add_subplot(gs[1]); axB.axis("off"); axB.set_xlim(0,1); axB.set_ylim(0,1)
axB.set_title("Four sites, hourly TMY",fontsize=11.5,loc="left",color=INK,pad=9)
rows=[("Riyadh","2419","3.94","+1.03","26","0.004"),
      ("Jodhpur","2216","3.18","+1.08","36","0.009"),
      ("Dhaka","1787","2.20","+1.09","46","0.000"),
      ("Seville","2141","2.31","+1.22","65","0.004")]
hdr=("Site","POA","wind","$\\Delta T_{max}$","$t_{clean}$","penalty")
sub=("","kWh/m²","m/s","K","d","%")
xs=[0.0,0.30,0.475,0.635,0.785,0.925]
for x,h,s in zip(xs,hdr,sub):
    axB.text(x,0.90,h,fontsize=9.0,color=INK,fontweight="bold")
    axB.text(x,0.825,s,fontsize=7.6,color=MUTED)
axB.plot([0,1],[0.785,0.785],color=INK,lw=1.1)
yv=0.66
for r in rows:
    for x,v in zip(xs,r):
        axB.text(x,yv,v,fontsize=9.2,
                 color=INK if x==0 else INK2,
                 fontweight="bold" if x==0 else "normal")
    axB.plot([0,1],[yv-0.055,yv-0.055],color=GRID,lw=0.8)
    yv-=0.145
axB.text(0,0.045,"$\\Delta T_{max}$ = near-black deposit, 20% optical loss.\n"
         "penalty = NPV cost of ignoring the coupling (10 m wind).",
         fontsize=8.2,color=MUTED,va="bottom")

# ---------- panel C: the headline numbers -------------------------------
axC=fig.add_subplot(gs[2]); axC.axis("off"); axC.set_xlim(0,1); axC.set_ylim(0,1)
axC.set_title("Consequence",fontsize=11.5,loc="left",color=INK,pad=9)
tiles=[("<0.01%","of NPV lost by ignoring the\ncoupling, four site cases",BLUE),
       ("0.075%","of NPV, one adverse parameter\nset (not a bound)",BLUE),
       ("~5×","factor by which indoor rigs\noverstate field $\\Delta T$",ORANGE)]
yv=0.94
for val,lab,col in tiles:
    axC.add_patch(FancyBboxPatch((0.0,yv-0.235),1.0,0.225,
        boxstyle="round,pad=0.014,rounding_size=0.02",linewidth=0,
        facecolor="#f1f1ee",zorder=1))
    axC.text(0.045,yv-0.045,val,fontsize=20,color=col,fontweight="bold",va="center")
    axC.text(0.045,yv-0.155,lab.replace("\n"," "),fontsize=8.4,color=INK2,va="center")
    yv-=0.28
axC.text(0,0.015,"Typical cleaning schedules need not model it.\n"
         "Published laboratory $\\Delta T$ values do need correcting.",
         fontsize=9.6,color=INK,va="bottom",style="italic")

fig.text(0.055,0.975,"When does soiling-induced heating matter?",
         fontsize=14.5,fontweight="bold",color=INK,va="top")
fig.text(0.055,0.895,"Bounding the soiling–thermal–degradation coupling in utility-scale photovoltaics",
         fontsize=10,color=MUTED,va="top")

fig.savefig("../figures/GraphicalAbstract.png",dpi=200,bbox_inches="tight")
fig.savefig("../figures/GraphicalAbstract.pdf",bbox_inches="tight")
print("ok")
