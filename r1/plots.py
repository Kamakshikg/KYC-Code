import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
main=pd.read_csv("results/heldout_main.csv"); sw=pd.read_csv("results/tuning_weight_sweep.csv")
front=pd.read_csv("results/tuning_pareto_front.csv"); tr=pd.read_csv("results/heldout_M5_selection_trace.csv"); ab=pd.read_csv("results/heldout_ablation.csv")
# Fig 1: accuracy vs decision time
fig,ax=plt.subplots(figsize=(8,5.5))
ax.scatter(sw.mdt,100*sw.acc,s=6,c="#cfd4da",label="CS weight sweep (1001 settings, tuning seeds)",zorder=1)
ax.plot(front.mdt,100*front.acc,c="#9aa3ad",lw=1,label="Pareto front of sweep (tuning seeds)",zorder=2)
col={"CS-default":"#d62728","CS-tuned":"#1f77b4"}
for _,r in main.iterrows():
    c=col.get(r.method,"#444444"); mk="D" if r.method.startswith("CS") else "o"
    ax.errorbar(r.DecisionTime,100*r.Accuracy,xerr=r.DecisionTime_ci,yerr=100*r.Accuracy_ci,fmt=mk,color=c,ms=8 if mk=="D" else 6,capsize=2,zorder=3)
    ax.annotate(r.method,(r.DecisionTime,100*r.Accuracy),textcoords="offset points",xytext=(6,-10 if r.method in("Latency-only","Two-metric (acc+speed)") else 5),fontsize=8,color=c)
ax.set_xlabel("Mean majority decision time (simulated seconds)  - lower is better"); ax.set_ylabel("Accuracy (%)  - higher is better")
ax.set_title("Held-out seeds 101-130: accuracy vs decision time (mean ± 95% CI)"); ax.legend(fontsize=8,loc="lower right"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/fig1_accuracy_vs_time.png",dpi=160); plt.close()
# Fig 2: M5 selection over time
fig,ax=plt.subplots(figsize=(8,4.8))
cols=[c for c in tr.columns if c.startswith("cases_")]; x=[int(c.split("_")[1].split("-")[0])+12 for c in cols]
for _,r in tr.iterrows():
    ax.plot(x,100*r[cols].values.astype(float),marker="o",ms=3,lw=2.2 if r.method.startswith("CS") else 1.2,label=r.method,
            color=col.get(r.method),ls="-" if r.method.startswith("CS") else "--")
ax.axvline(250,c="k",lw=1,ls=":"); ax.text(252,3,"M5 degrades",fontsize=8)
ax.set_xlabel("Evaluation case"); ax.set_ylabel("% of cases in which M5 is selected"); ax.set_title("Reaction to a degrading validator (held-out seeds, 25-case blocks)")
ax.legend(fontsize=7,ncol=2); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("results/fig2_degradation_response.png",dpi=160); plt.close()
# Fig 3: ablation
fig,axs=plt.subplots(1,2,figsize=(10,4))
for a,(b,t) in zip(axs,[("CS-default","CS-default weights"),("CS-tuned","CS-tuned weights")]):
    d=ab[ab.base==b]; xx=np.arange(len(d)); a.bar(xx-0.2,100*d.dAcc,0.4,label="Δ accuracy (pp)",color="#1f77b4"); a.bar(xx+0.2,d.dMDT_pct,0.4,label="Δ decision time (%)",color="#ff7f0e")
    a.axhline(0,c="k",lw=.8); a.set_xticks(xx); a.set_xticklabels(d.removed); a.set_title(f"Ablation: parameter removed ({t})",fontsize=9); a.legend(fontsize=7); a.grid(alpha=.3,axis="y")
plt.tight_layout(); plt.savefig("results/fig3_ablation.png",dpi=160); plt.close()
print("ok")
