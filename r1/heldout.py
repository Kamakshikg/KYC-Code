"""PHASE B: held-out seeds 101-130. Weights/thresholds locked before this script was run."""
import numpy as np, pandas as pd, json
from scipy import stats
from kyc_sim import *
SEEDS = list(range(101,131)); n=len(SEEDS); tcrit=stats.t.ppf(0.975,n-1)
W_TUNED = np.array(json.load(open("results/locked_weights.json"))["cs_tuned"])
data = {s: make_seed_data(s) for s in SEEDS}

def run(method, w):
    out=[]; traces=[]; recs=[]; sels=[]
    for s in SEEDS:
        a,f,fa,t,u,m5,sel = simulate(method,w,THETA,*data[s],0.95)
        out.append([a,f,fa,t,u]); traces.append(m5); recs.append(recovery_time(m5)); sels.append(sel)
    return np.array(out), np.array(traces), np.array(recs), np.array(sels)

configs = {"CS-default":(M_CS,DEFAULT_W), "CS-tuned":(M_CS,W_TUNED)}
for m in [M_RND,M_RR,M_ACC,M_LAT,M_AV,M_TWO,M_REP]:
    configs[METHODS[m]]=(m,DEFAULT_W)
R={k:run(*v) for k,v in configs.items()}

def ci(x): return tcrit*x.std(ddof=1)/np.sqrt(len(x))
cols=["Accuracy","FRR","FAR","DecisionTime","Unresolved"]
rows=[]
for k,(o,tr,rc,sel) in R.items():
    d={"method":k}
    for j,c in enumerate(cols[:4]): d[c]=o[:,j].mean(); d[c+"_ci"]=ci(o[:,j])
    d["Unresolved"]=o[:,4].mean(); d["M5_selected_pre"]=tr[:,:DRIFT_AT].mean(); d["M5_selected_post"]=tr[:,DRIFT_AT:].mean()
    d["Recovery_cases_mean"]=rc.mean(); d["Recovery_cases_median"]=np.median(rc); d["Never_recovered_seeds"]=int((rc>=250).sum())
    rows.append(d)
main=pd.DataFrame(rows); main.to_csv("results/heldout_main.csv",index=False)
print(main[["method","Accuracy","Accuracy_ci","FRR","FAR","DecisionTime","M5_selected_post","Recovery_cases_mean","Never_recovered_seeds"]].round(4).to_string(index=False))

# paired differences relative to each CS variant
def paired(a,b,j):  # a - b
    d=R[a][0][:,j]-R[b][0][:,j]; return d.mean(), ci(d)
prow=[]
for base in ["CS-default","CS-tuned"]:
    for k in R:
        if k==base: continue
        r={"vs":base,"other":k}
        for j,c in enumerate(["Accuracy","FRR","FAR","DecisionTime"]):
            m,h=paired(k,base,j); r[c+"_diff"]=m; r[c+"_ci"]=h
        prow.append(r)
pd.DataFrame(prow).to_csv("results/heldout_paired_vs_CS.csv",index=False)

# ablation (renormalise remaining weights)
abl=[]
pn=["VA","NRT","TC","AV","FRR_Score"]
for label,wbase in [("CS-default",DEFAULT_W),("CS-tuned",W_TUNED)]:
    full=R[label][0]
    for j in range(5):
        w=wbase.copy(); w[j]=0; w=w/w.sum() if w.sum()>0 else w
        o=run(M_CS,w)[0]
        dacc=o[:,0]-full[:,0]; dt=o[:,3]-full[:,3]
        abl.append(dict(base=label,removed=pn[j],acc=o[:,0].mean(),dAcc=dacc.mean(),dAcc_ci=ci(dacc),
                        mdt=o[:,3].mean(),dMDT=dt.mean(),dMDT_pct=100*dt.mean()/full[:,3].mean(),dMDT_ci=ci(dt),
                        far=o[:,2].mean()))
abl=pd.DataFrame(abl); abl.to_csv("results/heldout_ablation.csv",index=False)
print("\nABLATION"); print(abl.round(4).to_string(index=False))

# M5 selection trace in blocks of 25 cases, per method
blk=[]
for k,(o,tr,rc,sel) in R.items():
    b=tr.reshape(n,-1,25).mean(axis=2).mean(axis=0)
    blk.append(dict(method=k,**{f"cases_{i*25}-{i*25+24}":v for i,v in enumerate(b)}))
pd.DataFrame(blk).to_csv("results/heldout_M5_selection_trace.csv",index=False)
# overall per-validator selection frequency
sf=pd.DataFrame({k:v[3].mean(axis=0) for k,v in R.items()},index=NAMES).T; sf.to_csv("results/heldout_selection_frequency.csv")

# ---------------- hypothesis evaluation (thresholds fixed in the Step 1 spec) ----------------
print("\nHYPOTHESES")
H=[]
for X in ["CS-default","CS-tuned"]:
    ax=R[X][0]
    # H1
    ok1=True; det=[]
    for B in ["Random","Round-robin"]:
        da=ax[:,0]-R[B][0][:,0]; df=ax[:,1]-R[B][0][:,1]
        c1 = da.mean()>0 and (da.mean()-ci(da))>0
        c2 = df.mean()<0 and (df.mean()+ci(df))<0
        det.append(f"vs {B}: dAcc {da.mean():+.4f}±{ci(da):.4f}, dFRR {df.mean():+.4f}±{ci(df):.4f}")
        ok1 = ok1 and c1 and c2
    H.append((X,"H1 accuracy vs quality-blind",ok1,"; ".join(det)))
    # H2
    acc_o=R["Accuracy-only"][0]
    gap=acc_o[:,0].mean()-ax[:,0].mean(); tratio=ax[:,3].mean()/acc_o[:,3].mean()
    a_ok = gap<=0.02 and tratio<=0.85
    dominated=[]
    for B in ["Accuracy-only","Latency-only","Availability-only"]:
        ob=R[B][0]
        if ob[:,0].mean()>ax[:,0].mean() and ob[:,3].mean()<ax[:,3].mean(): dominated.append(B)
    b_ok = len(dominated)==0
    H.append((X,"H2 accuracy/speed trade-off",a_ok or b_ok,
              f"gap to accuracy-only {100*gap:.2f}pp (limit 2pp); time ratio {tratio:.3f} (limit 0.85) -> rule(a) {'pass' if a_ok else 'fail'}; "
              f"dominated by single-metric: {dominated if dominated else 'none'} -> rule(b) {'pass' if b_ok else 'fail'}"))
    # H3
    rcx=R[X][2].mean()
    others={B:R[B][2].mean() for B in ["Random","Round-robin","Availability-only"]}
    ok3 = rcx<=50 and all(rcx<v for v in others.values())
    H.append((X,"H3 recovery after degradation",ok3,f"mean recovery {rcx:.1f} cases (limit 50); others {{ {', '.join(f'{k}: {v:.1f}' for k,v in others.items())} }}; never recovered seeds {int((R[X][2]>=250).sum())}/{n}"))
    # H4
    a=abl[abl.base==X]; res=[]; ok4=True
    for _,r in a.iterrows():
        hit = (r.dAcc<=-0.005) or (r.dMDT_pct>=5.0)
        res.append(f"{r.removed}: dAcc {100*r.dAcc:+.2f}pp, dTime {r.dMDT_pct:+.1f}% -> {'matters' if hit else 'no clear effect'}")
        ok4 = ok4 and hit
    H.append((X,"H4 each parameter contributes",ok4,"; ".join(res)))
hd=pd.DataFrame(H,columns=["variant","hypothesis","supported","detail"]); hd.to_csv("results/hypothesis_results.csv",index=False)
for _,r in hd.iterrows(): print(f"[{r.variant}] {r.hypothesis}: {'SUPPORTED' if r.supported else 'NOT SUPPORTED'}\n    {r.detail}")
