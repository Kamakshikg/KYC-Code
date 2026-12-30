import numpy as np, json, sys
from scipy import stats
exec(open('../r1/kyc_sim.py').read().replace('cache=True','cache=False'))
W_T=np.array([.4,.1,.2,0,.3]); seeds=range(101,131); D={s:make_seed_data(s) for s in seeds}
def holm(p):
    o=np.argsort(p); out=np.empty(len(p)); r=0
    for i,j in enumerate(o): r=max(r,min(1,(len(p)-i)*p[j])); out[j]=r
    return out
cfg={"CSd":(0,DEFAULT_W),"CSt":(0,W_T)}
for m in range(1,8): cfg[METHODS[m]]=(m,DEFAULT_W)
R={}
for k,(m,w) in cfg.items():
    R[k]=[simulate(m,w,THETA,*D[s],0.95) for s in seeds]
    pre=np.array([x[5][200:250].mean() for x in R[k]]); rc=np.array([recovery_time(x[5]) for x in R[k]])
    post=np.array([x[5][250:].mean() for x in R[k]])
    act=rc[pre>=0.2]
    print(k,"pre",pre.mean().round(3),"n<0.2",(pre<0.2).sum(),"post",post.mean().round(3),"rc",rc.mean(),"rc|active",act.mean().round(1) if len(act) else None,len(act),"med",np.median(rc))
for col,n in [(0,"acc"),(3,"time")]:
    ks=[k for k in R if k!="CSt"]
    p=[]
    for k in ks:
        a=np.array([x[col] for x in R["CSt"]]); b=np.array([x[col] for x in R[k]])
        p.append(stats.wilcoxon(a,b).pvalue)
    for k,pp,h in zip(ks,p,holm(np.array(p))): print(n,k,f"{pp:.2e} holm {h:.2e}")
# threshold binding
for k in ["CSd","CSt"]: pass
for th in [0.0,0.4]:
    r=[simulate(0,W_T,th,*D[s],0.95) for s in seeds]; print("theta",th,np.mean([x[0] for x in r]),np.mean([x[3] for x in r]))
