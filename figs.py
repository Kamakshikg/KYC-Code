import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],"font.size":8,"axes.titlesize":8,"legend.fontsize":6.5,"axes.linewidth":.6,"savefig.dpi":400,"mathtext.fontset":"stix"})
def save(f,n): f.savefig(f"fig/{n}.png",bbox_inches="tight",pad_inches=.02); plt.close(f)
# 1 architecture
f,ax=plt.subplots(figsize=(3.45,4.3)); ax.set_xlim(0,10); ax.set_ylim(0,13); ax.axis("off")
def box(x,y,w,h,t,fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08",fc=fc,ec="black",lw=.7)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7)
def arr(a,b): ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=.8))
ys=[11.6,9.7,7.8,5.9,4.0,2.1,.2]
T=["KYC verification request","PoA/MSP eligibility\n(approved identity, online)","Contribution Score engine\nVA, NRT, TC, AV, FRR score","Rank and select top k = 3","Independent verification\nand 2-of-3 majority","Decision (or manual review);\nresponse times recorded","Ground truth (audit, review, dispute)\nupdates validator records"]
for i,(y,t) in enumerate(zip(ys,T)):
    box(1.4,y,6.6,1.15,t,"#e8eef7" if i in(2,3) else "#ffffff")
    if i<6: arr((4.7,y-.08),(4.7,ys[i+1]+1.23))
ax.plot([8.08,9.3,9.3],[.77,.77,8.37],c="black",lw=.8,ls="--"); arr((9.3,8.37),(8.08,8.37)); ax.text(9.55,4.6,"score update",rotation=90,va="center",fontsize=7)
save(f,"f1")
# 2 main trade-off
m=pd.read_csv("r1/results/heldout_main.csv"); sw=pd.read_csv("r1/results/tuning_weight_sweep.csv"); fr=pd.read_csv("r1/results/tuning_pareto_front.csv")
sty={"CS-default":("CS (design)","D","#c0392b"),"CS-tuned":("CS (tuned)","*","#1f4e99"),"CS-pooled":("CS (pooled)","*","#1f4e99"),"CS-R1tuned":("CS (R1 weights)","P","#2e8b57"),
"Random":("Random","o","#7f7f7f"),"Round-robin":("Round-robin","s","#7f7f7f"),"Accuracy-only":("Accuracy-only","^","#e67e22"),"Latency-only":("Latency-only","v","#8e44ad"),
"Availability-only":("Availability-only","<","#16a085"),"Two-metric (acc+speed)":("Two-metric",">","#a0522d"),"Reputation (decayed)":("Reputation","X","#000000")}
f,ax=plt.subplots(figsize=(3.45,3.3))
ax.scatter(sw.mdt,100*sw.acc,s=3,c="#d5d9de",label="Weight sweep (tuning seeds)",rasterized=True); ax.plot(fr.mdt,100*fr.acc,c="#8a939e",lw=.8,label="Sweep Pareto front")
for _,r in m.iterrows():
    l,mk,c=sty[r.method]; ax.errorbar(r.DecisionTime,100*r.Accuracy,xerr=r.DecisionTime_ci,yerr=100*r.Accuracy_ci,fmt=mk,color=c,ms=8 if mk=="*" else 4.5,capsize=1.5,elinewidth=.6,label=l)
ax.set_xlabel("Mean decision time (simulated s)"); ax.set_ylabel("Accuracy (%)"); ax.grid(alpha=.25); ax.legend(loc="upper center",bbox_to_anchor=(.45,-.17),ncol=3,frameon=False,columnspacing=.8,handletextpad=.3)
save(f,"f2")
# 3 ablation
ab=pd.read_csv("r1/results/heldout_ablation.csv"); names=["VA","NRT","TC","AV","FRR"]
f,axs=plt.subplots(2,1,figsize=(3.45,3.1),sharex=True)
for a,col,yl in [(axs[0],"dAcc","Δ accuracy (points)"),(axs[1],"dMDT_pct","Δ decision time (%)")]:
    for off,b,l,c,h in [(-.2,"CS-default","design weights","#c9a0a0",""),(.2,"CS-tuned","tuned weights","#1f4e99","")]:
        d=ab[ab.base==b]; a.bar(np.arange(5)+off,d[col]*(100 if col=="dAcc" else 1),.4,label=l,color=c,edgecolor="black",lw=.4)
    a.axhline(0,c="black",lw=.6); a.set_ylabel(yl); a.grid(alpha=.25,axis="y")
axs[0].legend(frameon=False); axs[1].set_xticks(range(5),names); axs[1].set_xlabel("Measure removed"); save(f,"f3")
# 4 degradation
tr=pd.read_csv("r1/results/heldout_M5_selection_trace.csv"); cols=[c for c in tr.columns if c.startswith("cases_")]; x=np.arange(len(cols))*25+12
f,ax=plt.subplots(figsize=(3.45,2.9))
for _,r in tr.iterrows():
    if r.method in ("CS-default","CS-tuned","Accuracy-only","Reputation (decayed)","Random","Latency-only"):
        l,mk,c=sty[r.method]; ax.plot(x,100*r[cols].values.astype(float),marker=mk,ms=5 if mk=="*" else 2.8,lw=1.6 if r.method=="CS-tuned" else .9,color=c,label=l)
ax.axvline(250,c="black",ls=":",lw=.8); ax.set_xlabel("Evaluation case"); ax.set_ylabel("M5 selected (% of cases)"); ax.grid(alpha=.25)
ax.legend(loc="upper center",bbox_to_anchor=(.45,-.2),ncol=3,frameon=False); save(f,"f4")
# 5 stress
s=pd.read_csv("r2/results/heldout_main.csv"); f,axs=plt.subplots(3,1,figsize=(3.45,5.6),sharex=True)
for a,scn,t in zip(axs,["R1","R2","R3"],["(a) R1: realistic base","(b) R2: delayed and noisy labels","(c) R3: abandonment and erratic timing"]):
    for _,r in s[(s.scenario==scn)&(s["mode"]=="W50")].iterrows():
        l,mk,c=sty[r.method]; a.errorbar(r.DecisionTime,100*r.Accuracy,xerr=r.Time_ci,yerr=100*r.Acc_ci,fmt=mk,color=c,ms=8 if mk=="*" else 4,capsize=1.2,elinewidth=.5,label=l)
    a.set_title(t); a.set_ylabel("Accuracy (%)"); a.grid(alpha=.25)
axs[2].set_xlabel("Mean decision time (simulated s)"); h,l=axs[0].get_legend_handles_labels(); axs[2].legend(h,l,loc="upper center",bbox_to_anchor=(.45,-.32),ncol=3,frameon=False,handletextpad=.3,columnspacing=.8); save(f,"f5")
# 6 sensitivity
se=pd.read_csv("r2/results/ext_sensitivity.csv"); f,axs=plt.subplots(3,1,figsize=(3.45,3.9),sharex=True); w=se[se.param=="window"]; xx=np.arange(len(w))
for a,col,ci,yl in [(axs[0],"acc","acc_ci","Accuracy (%)"),(axs[1],"time","time_ci","Decision time (s)"),(axs[2],"recovery",None,"Recovery (cases)")]:
    a.errorbar(xx,w[col],yerr=w[ci] if ci else None,marker="o",ms=3.5,color="#1f4e99",capsize=2,lw=1); a.set_ylabel(yl); a.grid(alpha=.25)
axs[2].set_xticks(xx,[int(v) for v in w.value]); axs[2].set_xlabel("Record window W (tasks)"); save(f,"f6")
# 7 scalability
sc=pd.read_csv("r2/results/ext_scalability.csv"); f,axs=plt.subplots(2,2,figsize=(3.45,3.5),sharex=True)
sm={"CS":"CS-pooled","Random":"Random","Accuracy-only":"Accuracy-only","Latency-only":"Latency-only","Reputation (decayed)":"Reputation (decayed)"}
for j,(case,t) in enumerate([("conflict","Speed–accuracy conflict"),("independent","Independent")]):
    for mth,k in sm.items():
        d=sc[(sc.case==case)&(sc.method==mth)]; l,mk,c=sty[k]; 
        for i,col in enumerate(["acc","time"]): axs[i,j].plot(range(4),d[col],marker=mk,ms=6 if mk=="*" else 3.5,color=c,lw=1,label="CS" if mth=="CS" else l)
    axs[0,j].set_title(t); axs[1,j].set_xticks(range(4),[5,10,20,50]); axs[1,j].set_xlabel("Validators N")
    for i in (0,1): axs[i,j].grid(alpha=.25)
for i,l in enumerate(["Accuracy (%)","Decision time (s)"]):
    axs[i,0].set_ylabel(l); lo=min(a.get_ylim()[0] for a in axs[i]); hi=max(a.get_ylim()[1] for a in axs[i])
    for a in axs[i]: a.set_ylim(lo,hi)
    axs[i,1].set_yticklabels([])
h,l=axs[0,0].get_legend_handles_labels(); f.legend(h,l,loc="lower center",bbox_to_anchor=(.52,-.09),ncol=3,frameon=False); f.tight_layout(pad=.4); save(f,"f7")
# 8 concentration
sf=pd.read_csv("r1/results/heldout_selection_frequency.csv",index_col=0)
keys=["CS-default","CS-tuned","Accuracy-only","Reputation (decayed)","Latency-only","Random"]; M=100*sf.loc[keys].values
f,ax=plt.subplots(figsize=(3.45,2.3)); ax.imshow(M,cmap="Blues",vmin=0,vmax=100,aspect="auto")
for i in range(M.shape[0]):
    for j in range(5): ax.text(j,i,f"{M[i,j]:.1f}",ha="center",va="center",fontsize=7,color="white" if M[i,j]>55 else "black")
ax.set_yticks(range(6),[sty[k][0] for k in keys]); ax.set_xticks(range(5),["M1","M2","M3","M4","M5"]); save(f,"f8")
print(sf.round(3).to_string())
