import numpy as np, pandas as pd, types, json
from scipy import stats
def ci(x): return stats.t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
def patch(path,name,V=5):
    s=open(path).read().replace("cache=True","cache=False").replace("V = 5 ",f"V = {V} ",1).replace("V = 5\n",f"V = {V}\n",1)
    a="                    else:"
    i=s.index("if method == M_CS:"); j=s.index("    else:  # reputation",i) if "# reputation" in s else s.index("                    else:\n                        val[v] = (rep_s",i)
    j=s.rfind("\n",0,j+1)+1 if s[j-1]!="\n" else j
    # method 8: accuracy floor; theta carries delta
    s=s[:i]+'''if method == 8:
                        best_va = -1.0
                        for q in range(V):
                            if online[q, c] and sc[q, 0] > best_va:
                                best_va = sc[q, 0]
                        if sc[v, 0] >= best_va - theta - 1e-12:
                            val[v] = 10.0 + sc[v, 1]
                        else:
                            val[v] = sc[v, 0]
                    elif method == M_CS:'''+s[i+len("if method == M_CS:"):]
    m=types.ModuleType(name); exec(compile(s,name,"exec"),m.__dict__); return m
R1=patch("../r1/kyc_sim.py","a"); R2=patch("kyc_sim2.py","b")
def run(kind,scn,method,param,data,mod=None):
    out=[]
    for s,d in data.items():
        if kind=="main":
            w=np.array([.4,.1,.2,0,.3])
            x=R1.simulate(method,w,param,*d,0.95); rec=R1.recovery_time(x[5])
        else:
            S=mod or R2; w=np.array([.7,.1,0,0,.2]); p=S.SCENARIOS[scn]
            x=S.simulate(method,w,param,0,0.95,50,p["delay"],0.95,*d); rec=S.recovery_time(x[5])
        out.append([x[0],x[3],rec,x[1],x[2],(x[6]<0.01).mean()])
    return np.array(out)
SETS=["main","R1","R2","R3"]
def data(scn,seeds): return {s:(R1.make_seed_data(s) if scn=="main" else R2.make_seed_data(s,scn)) for s in seeds}
grid=np.round(np.arange(0,0.201,0.01),2)
T={}
for scn in SETS:
    D=data(scn,range(501,531)); k="main" if scn=="main" else "r"
    ref=run(k,scn,3,0.4,D)
    T[scn]=[(run(k,scn,8,d,D),ref) for d in grid]
def choose(sets):
    rows=[]
    for i,d in enumerate(grid):
        gap=np.mean([100*(T[s][i][1][:,0]-T[s][i][0][:,0]).mean() for s in sets])
        ratio=np.mean([T[s][i][0][:,1].mean()/T[s][i][1][:,1].mean() for s in sets])
        rows.append((d,gap,ratio))
    print(sets,[(float(d),round(float(g),2),round(float(r),3)) for d,g,r in rows])
    ok=[r for r in rows if r[1]<=0.5]; return float(min(ok,key=lambda r:r[2])[0]) if ok else 0.0
dm=choose(["main"]); dp=choose(["R1","R2","R3"]); print("delta",dm,dp)
json.dump(dict(main=dm,pooled=dp),open("results/floor_locked.json","w"))
rows=[]
for scn in SETS:
    D=data(scn,range(601,631)); k="main" if scn=="main" else "r"; d=dm if scn=="main" else dp
    R={n:run(k,scn,m,p,D) for n,m,p in [("floor",8,d),("accuracy",3,.4),("score",0,.4),("reputation",7,.4),("random",1,.4)]}
    for n,o in R.items():
        f=R["floor"]
        rows.append(dict(setting=scn,method=n,acc=100*o[:,0].mean(),acc_ci=100*ci(o[:,0]),time=o[:,1].mean(),time_ci=ci(o[:,1]),recovery=o[:,2].mean(),never=int((o[:,2]>=250).sum()),frr=100*o[:,3].mean(),far=100*o[:,4].mean(),
            floor_minus_acc=100*(f[:,0]-o[:,0]).mean(),diff_ci=100*ci(f[:,0]-o[:,0]),time_ratio_floor=f[:,1].mean()/o[:,1].mean()))
res=pd.DataFrame(rows); res.to_csv("results/floor_heldout.csv",index=False); print(res.round(3).to_string(index=False))
rows=[]
for V in [5,10,20,50]:
    S=patch("kyc_sim2.py",f"v{V}",V)
    for case in ["conflict","independent"]:
        R={n:[] for n in ["floor","accuracy","score","random"]}
        for seed in range(701,731):
            g=np.random.default_rng(10000+seed); d=g.random(V); d2=d if case=="conflict" else g.random(V)
            mu=0.6+2.4*d; fa=np.clip(0.30-0.26*d2+g.normal(0,.02,V),.02,.4); fr=np.clip(0.08-0.07*d2+g.normal(0,.005,V),.005,.1)
            p=S._base(); p.update(fr=fr,fa=fa,mu=mu,sd=0.2*mu,up=g.uniform(.70,.97,V),fr_post=0.10,fa_post=0.35)
            S.SCENARIOS["X"]=p; D={seed:S.make_seed_data(seed,"X")}
            for n,m,pm in [("floor",8,dp),("accuracy",3,.4),("score",0,.4),("random",1,.4)]: R[n].append(run("r","X",m,pm,D,S)[0])
        R={n:np.array(v) for n,v in R.items()}
        for n,o in R.items(): rows.append(dict(N=V,case=case,method=n,acc=100*o[:,0].mean(),time=o[:,1].mean(),idle=100*o[:,5].mean(),floor_minus=100*(R["floor"][:,0]-o[:,0]).mean(),diff_ci=100*ci(R["floor"][:,0]-o[:,0])))
sc=pd.DataFrame(rows); sc.to_csv("results/floor_scalability.csv",index=False); print(sc.round(3).to_string(index=False))
