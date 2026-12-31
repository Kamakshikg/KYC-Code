# Two-measure score (VA + NRT) tuned by the same rule as the five-measure score. Added after the main results.
import numpy as np, pandas as pd
from scipy import stats
exec(open('kyc_sim.py').read().replace('cache=True', 'cache=False'))
def ci(x): return stats.t.ppf(.975, len(x)-1)*np.std(x, ddof=1)/np.sqrt(len(x))
TS = {s: make_seed_data(s) for s in range(1, 31)}
HS = {s: make_seed_data(s) for s in range(101, 131)}
def run(D, w):
    r = [simulate(0, np.array(w, float), THETA, *D[s], 0.95) for s in D]
    return np.array([x[0] for x in r]), np.array([x[3] for x in r]), np.array([recovery_time(x[5]) for x in r])
cap = 0.85*np.mean([simulate(3, DEFAULT_W, THETA, *TS[s], 0.95)[3] for s in TS])
full = run(HS, [.4, .1, .2, 0, .3])
rows = []
for label, steps in [("step 0.1", 10), ("step 0.005", 200)]:
    cand = []
    for i in range(steps+1):
        w = [i/steps, (steps-i)/steps, 0, 0, 0]
        a, t, _ = run(TS, w)
        if t.mean() <= cap: cand.append((a.mean(), w))
    w = max(cand)[1]
    a, t, rc = run(HS, w)
    rows.append(dict(grid=label, w_va=w[0], w_nrt=w[1], acc=100*a.mean(), acc_ci=100*ci(a), time=t.mean(), time_ci=ci(t), recovery=rc.mean(),
        full_minus_acc=100*(full[0]-a).mean(), diff_acc_ci=100*ci(full[0]-a), full_minus_time=(full[1]-t).mean(), diff_time_ci=ci(full[1]-t)))
res = pd.DataFrame(rows); res.to_csv('results/two_measure.csv', index=False); print(res.round(3).T.to_string())
