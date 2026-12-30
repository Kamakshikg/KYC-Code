# Chaincode scoring (JavaScript) against an independent NumPy version of the same equations.
import json, subprocess, pathlib, numpy as np
g = np.random.default_rng(1); W = np.array([.4,.1,.2,0,.3]); cases = []; exp = []
for _ in range(500):
    recs = []
    for v in range(5):
        n = int(g.integers(0, 51)); gen = (g.random(n) < .9).astype(int); c = (g.random(n) < .9).astype(int)
        recs.append(dict(out=[[int(a), int(b), int(b and not a)] for a, b in zip(c, gen)],
                         rt=g.lognormal(0, .5, n).tolist(), hb=(g.random(int(g.integers(0, 169))) < .9).astype(int).tolist()))
    mu = np.array([np.mean(r["rt"]) if r["rt"] else 1.0 for r in recs]); row = []
    for i, r in enumerate(recs):
        o = np.array(r["out"]).reshape(-1, 3)
        va = o[:,0].mean() if len(o) else .5
        fs = 1 - (o[:,2].sum()/o[:,1].sum() if o[:,1].sum() else 0)
        tc = 1 - min(1, np.std(r["rt"])/mu[i]) if r["rt"] else .5
        av = np.mean(r["hb"]) if r["hb"] else 1.0
        nrt = 1 - (mu[i]-mu.min())/(mu.max()-mu.min()) if mu.max()-mu.min() > 1e-12 else .5
        row.append(float(W @ [va, nrt, tc, av, fs]))
    cases.append(recs); exp.append(row)
js = subprocess.run(["node", str(pathlib.Path(__file__).parent/"parity.js")], input=json.dumps(cases), capture_output=True, text=True, check=True).stdout
d = np.abs(np.array(json.loads(js)) - np.array(exp)).max()
print("max difference", d); assert d < 1e-9
