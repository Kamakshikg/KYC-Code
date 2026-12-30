import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif"],"font.size":8,"legend.fontsize":6.5,"savefig.dpi":400})
a=pd.read_csv("results/fabric_all.csv"); a["ok"]=100*a.Succ/(a.Succ+a.Fail); g=a.groupby("Name")[["ok","Avg Latency (s)"]].mean()
f,ax=plt.subplots(2,1,figsize=(3.45,3.6)); x=[25,50,100,200]
for op,l,m in [("record","Record (baseline)","o"),("select","Select","s"),("update","Direct update (successful)","^"),("append","Append","x")]:
    ax[0].plot(range(4),[g.loc[f"{op}-N5-{t}tps","Avg Latency (s)"] for t in x],marker=m,lw=.9,ms=4,label=l)
ax[0].set_xticks(range(4),x); ax[0].set_xlabel("(a) Send rate (TPS), N = 5"); ax[0].set_ylabel("Mean latency (s)"); ax[0].legend(frameon=False)
N=[5,10,20,50]; obs=[g.loc["update-N5-50tps","ok"]]+[g.loc[f"update-N{n}-50tps","ok"] for n in N[1:]]
ax[1].plot(range(4),obs,"^-",label="Measured",lw=.9); ax[1].plot(range(4),[10.0,20.9,33.3,54.0],"o--",label="Block model, random trio",lw=.9)
ax[1].plot(range(4),[10]*4,":",color="black",label="Block model, same trio every case")
ax[1].set_xticks(range(4),N); ax[1].set_xlabel("(b) Validator records N, 50 TPS"); ax[1].set_ylabel("Direct updates succeeding (%)"); ax[1].set_ylim(0,70); ax[1].legend(frameon=False)
for q in ax: q.grid(alpha=.25)
f.tight_layout(pad=.4); import os; os.makedirs("fig",exist_ok=True); f.savefig("fig/f9.png",bbox_inches="tight",pad_inches=.02)
