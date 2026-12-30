import pandas as pd, numpy as np
fr=[]
for r in (1,2,3):
    t=next(t for t in pd.read_html(f"results/report_{r}.html") if {"Name","Succ","Fail"}<=set(t.columns))
    fr.append(t.drop_duplicates("Name").assign(rep=r))
a=pd.concat(fr); a.to_csv("results/fabric_all.csv",index=False)
a=a[~a.Name.str.startswith("init")].copy()
a["ok"]=100*a.Succ/(a.Succ+a.Fail)
g=a.groupby("Name",sort=False)[["Succ","Fail","ok","Avg Latency (s)","Throughput (TPS)"]].agg(["mean","std"]); print(g.round(3).to_string())
print("rows",len(a),"fails non-update",a[~a.Name.str.startswith("update")].Fail.sum())
