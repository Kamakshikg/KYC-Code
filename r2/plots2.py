import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
m=pd.read_csv("results/heldout_main.csv"); ab=pd.read_csv("results/heldout_ablation.csv")
fig,axs=plt.subplots(1,3,figsize=(15,4.8),sharey=False)
for a,scn,t in zip(axs,["R1","R2","R3"],["R1 Realistic base","R2 Delayed + noisy feedback","R3 Abandonment + erratic timing"]):
    d=m[(m.scenario==scn)&(m["mode"]=="W50")]
    for _,r in d.iterrows():
        cs=r.method.startswith("CS"); c={"CS-default":"#d62728","CS-pooled":"#1f77b4","CS-R1tuned":"#2ca02c"}.get(r.method,"#555")
        a.errorbar(r.DecisionTime,100*r.Accuracy,xerr=r.Time_ci,yerr=100*r.Acc_ci,fmt="D" if cs else "o",color=c,ms=7 if cs else 5,capsize=2)
        a.annotate(r.method.replace(" (decayed)","").replace(" (acc+speed)",""),(r.DecisionTime,100*r.Accuracy),textcoords="offset points",xytext=(4,4),fontsize=7,color=c)
    a.set_title(t,fontsize=10); a.set_xlabel("Decision time (simulated s)"); a.grid(alpha=.3)
axs[0].set_ylabel("Accuracy (%)")
fig.suptitle("Round 2, held-out seeds 301-330 (mean ± 95% CI)",fontsize=11); plt.tight_layout(); plt.savefig("results/fig1_round2_accuracy_vs_time.png",dpi=150); plt.close()
fig,ax=plt.subplots(figsize=(8,4.2))
meths=["CS-default","CS-pooled","Random","Accuracy-only","Availability-only","Reputation (decayed)"]
x=np.arange(len(meths))
for off,mode,c in [(-0.2,"W50","#1f77b4"),(0.2,"EMA","#ff7f0e")]:
    v=[m[(m.scenario=="R1")&(m["mode"]==mode)&(m.method==k)].Recovery_mean.iloc[0] for k in meths]
    ax.bar(x+off,v,0.4,label={"W50":"50-task window","EMA":"decayed (adaptive)"}[mode],color=c)
ax.axhline(50,c="k",ls=":",lw=1); ax.text(len(meths)-0.5,54,"limit 50",fontsize=8,ha="right")
ax.set_xticks(x); ax.set_xticklabels([k.replace(" (decayed)","") for k in meths],fontsize=8,rotation=15)
ax.set_ylabel("Mean cases until degraded validator dropped (250 = never)"); ax.set_title("R1: reaction to a degrading validator, held-out"); ax.legend(fontsize=8); ax.grid(alpha=.3,axis="y")
plt.tight_layout(); plt.savefig("results/fig2_round2_recovery.png",dpi=150); plt.close(); print("ok")
