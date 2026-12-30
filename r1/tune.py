"""PHASE A: tuning seeds 1-30 only. Held-out seeds (101-130) are NOT touched here."""
import numpy as np, pandas as pd, json
from kyc_sim import *
TUNE_SEEDS = list(range(1,31))
data = {s: make_seed_data(s) for s in TUNE_SEEDS}

def run_all(method, w):
    r = np.array([simulate(method, w, THETA, *data[s], 0.95)[:5] for s in TUNE_SEEDS])
    return r.mean(axis=0)   # acc, frr, far, mdt, unres

# baselines on tuning seeds
rows=[]
for m in range(8):
    a=run_all(m, DEFAULT_W)
    rows.append(dict(method=METHODS[m], acc=a[0], frr=a[1], far=a[2], mdt=a[3]))
base=pd.DataFrame(rows); base.to_csv("results/tuning_baselines.csv",index=False)
print(base.round(4).to_string(index=False))

# weight sweep (step 0.1 -> 1001 combos), CS only
grid = weight_grid(0.1)
res=[]
for w in grid:
    a=run_all(M_CS, w)
    res.append([*w, *a[:4]])
sweep=pd.DataFrame(res, columns=["w_VA","w_NRT","w_TC","w_AV","w_FRR","acc","frr","far","mdt"])
sweep.to_csv("results/tuning_weight_sweep.csv",index=False)
print("\nsweep configs:",len(sweep))
print("acc range %.4f-%.4f ; mdt range %.3f-%.3f"%(sweep.acc.min(),sweep.acc.max(),sweep.mdt.min(),sweep.mdt.max()))

# LOCKED selection rule (fixed before looking at held-out data):
# CS-tuned = config with highest tuning accuracy among configs whose mean decision time
#            <= 0.85 x accuracy-only's mean decision time on the tuning seeds.
acc_mdt = base.loc[base.method=="Accuracy-only","mdt"].iloc[0]
cand = sweep[sweep.mdt <= 0.85*acc_mdt]
print("\naccuracy-only mdt %.3f -> limit %.3f ; feasible configs: %d"%(acc_mdt,0.85*acc_mdt,len(cand)))
if len(cand):
    best = cand.sort_values(["acc","mdt"],ascending=[False,True]).iloc[0]
else:
    best = sweep.sort_values(["acc","mdt"],ascending=[False,True]).iloc[0]
w_t = [float(best[c]) for c in ["w_VA","w_NRT","w_TC","w_AV","w_FRR"]]
print("CS-tuned weights (VA,NRT,TC,AV,FRR):", w_t, " tuning acc %.4f mdt %.3f"%(best.acc,best.mdt))
dflt = sweep[(np.isclose(sweep.w_VA,.35,atol=.06))].head(0)
json.dump(dict(cs_tuned=w_t), open("results/locked_weights.json","w"))
# Pareto front of the sweep (higher acc, lower mdt)
s=sweep.sort_values(["mdt","acc"],ascending=[True,False]).reset_index(drop=True)
front=[];bestacc=-1
for i,r in s.iterrows():
    if r.acc>bestacc+1e-12: front.append(i); bestacc=r.acc
s.loc[front].to_csv("results/tuning_pareto_front.csv",index=False)
print("Pareto-front size:",len(front))
