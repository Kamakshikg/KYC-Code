"""ROUND 2 PHASE A: tuning seeds 201-230 only, pooled over R1-R3, W50 mode."""
import numpy as np, pandas as pd, json
from kyc_sim2 import *
TUNE=list(range(201,231))
data={scn:{s:make_seed_data(s,scn) for s in TUNE} for scn in SCEN_NAMES}

def mean_metrics(method,w,scn):
    o,_,_=run_method(method,w,"W50",data[scn],TUNE,scn); return o.mean(axis=0)  # acc,frr,far,mdt,unres

# baselines per scenario (tuning)
rows=[]
for scn in SCEN_NAMES:
    for m in range(8):
        a=mean_metrics(m,DEFAULT_W,scn); rows.append(dict(scenario=scn,method=METHODS[m],acc=a[0],frr=a[1],far=a[2],mdt=a[3],unres=a[4]))
base=pd.DataFrame(rows); base.to_csv("results/tuning_baselines.csv",index=False)
print(base[base.method.isin(["Random","Accuracy-only","Reputation (decayed)","CS"])].round(4).to_string(index=False))
acc_mdt={scn:base[(base.scenario==scn)&(base.method=="Accuracy-only")].mdt.iloc[0] for scn in SCEN_NAMES}

grid=weight_grid(0.1); res=[]
for w in grid:
    accs=[];ratios=[]
    for scn in SCEN_NAMES:
        a=mean_metrics(M_CS,w,scn); accs.append(a[0]); ratios.append(a[3]/acc_mdt[scn])
    res.append([*w,np.mean(accs),np.mean(ratios),*accs])
sw=pd.DataFrame(res,columns=["w_VA","w_NRT","w_TC","w_AV","w_FRR","acc_pooled","time_ratio_pooled","acc_R1","acc_R2","acc_R3"])
sw.to_csv("results/tuning_weight_sweep.csv",index=False)
cand=sw[sw.time_ratio_pooled<=0.85]
print("\nfeasible configs (pooled time ratio <= 0.85):",len(cand),"of",len(sw))
best=(cand if len(cand) else sw).sort_values(["acc_pooled","time_ratio_pooled"],ascending=[False,True]).iloc[0]
w=[float(best[c]) for c in ["w_VA","w_NRT","w_TC","w_AV","w_FRR"]]
print("POOLED CS-tuned weights (VA,NRT,TC,AV,FRR):",w,"pooled tuning acc %.4f time ratio %.3f"%(best.acc_pooled,best.time_ratio_pooled))
print("top 5 feasible:"); print(cand.sort_values("acc_pooled",ascending=False).head(5).round(4).to_string(index=False))
json.dump(dict(cs_pooled_tuned=w),open("results/locked_weights.json","w"))
