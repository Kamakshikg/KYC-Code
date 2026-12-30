import numpy as np, pandas as pd, types, re
from scipy import stats
src=open("kyc_sim2.py").read()
def build(V=5,WMAX=50):
    s=src.replace("cache=True","cache=False").replace("V = 5\n",f"V = {V}\n",1).replace("WMAX = 50\n",f"WMAX = {WMAX}\n",1)
    m=types.ModuleType(f"sim_{V}_{WMAX}"); exec(compile(s,m.__name__,"exec"),m.__dict__); return m
W=np.array([0.7,0.1,0.0,0.0,0.2])
def ci(x): return stats.t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
def one(S,m,data,mode=0,lam=0.95,win=50,theta=0.4,delay=0):
    return S.simulate(m,W if m==0 else S.DEFAULT_W,theta,mode,lam,win,delay,0.95,*data)
# ---- sensitivity (R1, seeds 301-330)
S=build(5,200); seeds=range(301,331); D={s:S.make_seed_data(s,"R1") for s in seeds}
rows=[]
def run(label,val,**kw):
    r=[one(S,0,D[s],**kw) for s in seeds]
    a=np.array([x[0] for x in r]); t=np.array([x[3] for x in r]); rc=np.array([S.recovery_time(x[5]) for x in r])
    rows.append((label,val,100*a.mean(),100*ci(a),t.mean(),ci(t),rc.mean(),int((rc>=250).sum())))
for w in [10,20,30,50,100,200]: run("window",w,win=w)
for l in [0.90,0.95,0.98]: run("decay",l,mode=1,lam=l)
for th in [0.0,0.4,0.6,0.8]: run("theta",th,theta=th)
sen=pd.DataFrame(rows,columns="param value acc acc_ci time time_ci recovery never".split()); sen.to_csv("results/ext_sensitivity.csv",index=False); print(sen.round(3).to_string(index=False))
# ---- scalability (random heterogeneous validators, seeds 401-430)
rows=[]
for V in [5,10,20,50]:
  S=build(V)
  for corr in [True,False]:
    res={k:[] for k in [0,1,3,4,7]}
    for seed in range(401,431):
        g=np.random.default_rng(10000+seed)
        d=g.random(V); d2=d if corr else g.random(V)
        mu=0.6+2.4*d; fa=np.clip(0.30-0.26*d2+g.normal(0,.02,V),.02,.4); fr=np.clip(0.08-0.07*d2+g.normal(0,.005,V),.005,.1)
        p=S._base(); p.update(fr=fr,fa=fa,mu=mu,sd=0.2*mu,up=g.uniform(.70,.97,V),fr_post=0.10,fa_post=0.35)
        S.SCENARIOS["X"]=p; data=S.make_seed_data(seed,"X")
        for m in res:
            x=one(S,m,data); res[m].append((x[0],x[3],x[6].max()/1.0,int((x[6]<0.01).sum())/V))
    for m,v in res.items():
        v=np.array(v); rows.append((V,"conflict" if corr else "independent",S.METHODS[m],100*v[:,0].mean(),100*ci(v[:,0]),v[:,1].mean(),ci(v[:,1]),v[:,2].mean(),v[:,3].mean()))
sc=pd.DataFrame(rows,columns="N case method acc acc_ci time time_ci maxshare idle".split()); sc.to_csv("results/ext_scalability.csv",index=False); print(sc.round(3).to_string(index=False))
