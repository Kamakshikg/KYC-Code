"""ROUND 2 PHASE B: held-out seeds 301-330. Weights locked in results/locked_weights.json before this run."""
import numpy as np, pandas as pd, json
from scipy import stats
from kyc_sim2 import *
SEEDS=list(range(301,331)); n=len(SEEDS); tcrit=stats.t.ppf(0.975,n-1)
W_POOL=np.array(json.load(open("results/locked_weights.json"))["cs_pooled_tuned"])
def ci(x): return tcrit*np.std(x,ddof=1)/np.sqrt(len(x))
data={scn:{s:make_seed_data(s,scn) for s in SEEDS} for scn in SCEN_NAMES}

variants={"CS-default":(M_CS,DEFAULT_W),"CS-R1tuned":(M_CS,R1_TUNED_W),"CS-pooled":(M_CS,W_POOL)}
for m in [M_RND,M_RR,M_ACC,M_LAT,M_AV,M_TWO,M_REP]: variants[METHODS[m]]=(m,DEFAULT_W)
R={}   # (scn,mode,name) -> (metrics[n,5], sel[n,500], freq)
for scn in SCEN_NAMES:
    for mode in MODES:
        for name,(m,w) in variants.items():
            R[(scn,mode,name)]=run_method(m,w,mode,data[scn],SEEDS,scn)

rows=[]
for (scn,mode,name),(o,sel,fq) in R.items():
    rc=np.array([recovery_time(s) for s in sel])
    rows.append(dict(scenario=scn,mode=mode,method=name,Accuracy=o[:,0].mean(),Acc_ci=ci(o[:,0]),FRR=o[:,1].mean(),FAR=o[:,2].mean(),
        DecisionTime=o[:,3].mean(),Time_ci=ci(o[:,3]),Unresolved=o[:,4].mean(),Recovery_mean=rc.mean(),Never_recovered=int((rc>=250).sum())))
main=pd.DataFrame(rows); main.to_csv("results/heldout_main.csv",index=False)
pd.set_option("display.width",200)
for scn in SCEN_NAMES:
    print("\n=== ",scn," (W50 mode) ===")
    print(main[(main.scenario==scn)&(main["mode"]=="W50")][["method","Accuracy","Acc_ci","FRR","FAR","DecisionTime","Unresolved","Recovery_mean","Never_recovered"]].round(4).to_string(index=False))
print("\n=== EMA mode, selected methods ===")
print(main[(main["mode"]=="EMA")&main.method.isin(["CS-default","CS-pooled","Accuracy-only","Reputation (decayed)","Random"])][["scenario","method","Accuracy","DecisionTime","Recovery_mean","Never_recovered"]].round(4).to_string(index=False))

def acc(scn,mode,name): return R[(scn,mode,name)][0]
# paired diffs vs CS-pooled (W50)
pr=[]
for scn in SCEN_NAMES:
    for name in variants:
        if name=="CS-pooled": continue
        d=acc(scn,"W50",name)-acc(scn,"W50","CS-pooled")
        pr.append(dict(scenario=scn,other=name,dAcc=d[:,0].mean(),dAcc_ci=ci(d[:,0]),dFRR=d[:,1].mean(),dFAR=d[:,2].mean(),dTime=d[:,3].mean(),dTime_ci=ci(d[:,3])))
pd.DataFrame(pr).to_csv("results/heldout_paired_vs_CSpooled.csv",index=False)

# ablation (all scenarios, W50, renormalised)
pn=["VA","NRT","TC","AV","FRR_Score"]; ab=[]
for label,wb in [("CS-default",DEFAULT_W),("CS-pooled",W_POOL)]:
    for scn in SCEN_NAMES:
        full=acc(scn,"W50",label)
        for j in range(5):
            if wb[j]==0: 
                ab.append(dict(base=label,scenario=scn,removed=pn[j],applicable=False,dAcc_pp=0.0,dTime_pct=0.0)); continue
            w=wb.copy(); w[j]=0; w=w/w.sum()
            o,_,_=run_method(M_CS,w,"W50",data[scn],SEEDS,scn)
            ab.append(dict(base=label,scenario=scn,removed=pn[j],applicable=True,dAcc_pp=100*(o[:,0]-full[:,0]).mean(),
                           dAcc_ci_pp=100*ci(o[:,0]-full[:,0]),dTime_pct=100*(o[:,3]-full[:,3]).mean()/full[:,3].mean()))
ab=pd.DataFrame(ab); ab.to_csv("results/heldout_ablation.csv",index=False)
print("\nABLATION (R3 only shown)"); print(ab[ab.scenario=="R3"].round(3).to_string(index=False))

# ---------------- hypotheses ----------------
print("\nHYPOTHESES"); H=[]
# X1
det=[];ok=True
for scn in SCEN_NAMES:
    a=acc(scn,"W50","CS-pooled"); b=acc(scn,"W50","Accuracy-only")
    gap=100*(b[:,0].mean()-a[:,0].mean()); ratio=a[:,3].mean()/b[:,3].mean()
    det.append(f"{scn}: gap {gap:.2f}pp, time ratio {ratio:.3f}"); ok=ok and gap<=2 and ratio<=0.85
H.append(("X1 trade-off holds under stress",ok,"; ".join(det)))
# X2
det=[];ok=False
for scn in ["R2","R3"]:
    a=acc(scn,"W50","CS-pooled")
    for B in ["Accuracy-only","Reputation (decayed)"]:
        d=a[:,0]-acc(scn,"W50",B)[:,0]; win=d.mean()>0 and d.mean()-ci(d)>0
        det.append(f"{scn} CS-pooled minus {B}: {100*d.mean():+.3f}±{100*ci(d):.3f}pp"); 
    wa=all((a[:,0]-acc(scn,"W50",B)[:,0]).mean()-ci(a[:,0]-acc(scn,"W50",B)[:,0])>0 for B in ["Accuracy-only","Reputation (decayed)"])
    ok=ok or wa
H.append(("X2 CS beats accuracy-only in a stress scenario",ok,"; ".join(det)))
# X3
det=[];ok=True
for scn in SCEN_NAMES:
    a=acc(scn,"W50","CS-pooled")
    for B in ["Random","Round-robin"]:
        d=a[:,0]-acc(scn,"W50",B)[:,0]; good=d.mean()-ci(d)>0
        det.append(f"{scn} vs {B}: {100*d.mean():+.3f}±{100*ci(d):.3f}pp {'ok' if good else 'no'}"); ok=ok and good
H.append(("X3 beats quality-blind in every scenario",ok,"; ".join(det)))
# X4
det=[];ok=True;anyapp=False
for base in ["CS-default","CS-pooled"]:
    for p in ["AV","TC"]:
        r=ab[(ab.base==base)&(ab.scenario=="R3")&(ab.removed==p)].iloc[0]
        if not r.applicable: det.append(f"{base} remove {p}: n/a (weight already 0)"); continue
        anyapp=True; hit=abs(r.dAcc_pp)>=0.5 or abs(r.dTime_pct)>=5
        det.append(f"{base} remove {p}: dAcc {r.dAcc_pp:+.2f}pp, dTime {r.dTime_pct:+.1f}% -> {'matters' if hit else 'no clear effect'}"); ok=ok and hit
H.append(("X4 AV/TC matter in R3 (where applicable)",ok and anyapp,"; ".join(det)))
# X5
rw=np.array([recovery_time(s) for s in R[("R1","W50","CS-pooled")][1]]); re=np.array([recovery_time(s) for s in R[("R1","EMA","CS-pooled")][1]])
d=rw-re; ok5=re.mean()<=50 and d.mean()-ci(d)>0
H.append(("X5 adaptive stats speed recovery (R1)",ok5,f"W50 mean {rw.mean():.1f} cases; EMA mean {re.mean():.1f}; paired diff {d.mean():.1f}±{ci(d):.1f}"))
hd=pd.DataFrame(H,columns=["hypothesis","supported","detail"]); hd.to_csv("results/hypothesis_results.csv",index=False)
for _,r in hd.iterrows(): print(f"{r.hypothesis}: {'SUPPORTED' if r.supported else 'NOT SUPPORTED'}\n    {r.detail}")
