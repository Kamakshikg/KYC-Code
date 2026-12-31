# Attack tests, added after the main results. Fixed before running: attacks start at evaluation case 250;
# collusion = two validators approve every fraudulent case they receive (all 10 pairs);
# label attacks = (a) every error of M3 recorded as correct, (b) 30% of M2's records marked wrong.
import numpy as np, pandas as pd, itertools
from scipy import stats
src = open('kyc_sim.py').read().replace('cache=True', 'cache=False')
def sub(a, b):
    global src
    assert src.count(a) == 1, a; src = src.replace(a, b)
sub("def simulate(method, w, theta, genuine, online, dec, rt, keys, rep_decay):",
    "def simulate(method, w, theta, genuine, online, dec, rt, keys, rep_decay, attack, noise):")
sub("    n_correct = 0\n", "    n_correct = 0\n    post = np.zeros(3)  # correct, fraud cases, fraud accepted (from case 250)\n")
sub("            p = ptr[v]\n            c_buf[v, p] = correct",
    """            bad_fr = genuine[c] and d == 0
            if c >= WARM + DRIFT_AT:
                if attack == 1 and v == 2:
                    correct = 1.0
                    bad_fr = False
                if attack == 2 and v == 1 and noise[c] < 0.3:
                    correct = 0.0
            p = ptr[v]
            c_buf[v, p] = correct""")
sub("fr_buf[v, p] = 1.0 if (genuine[c] and d == 0) else 0.0", "fr_buf[v, p] = 1.0 if bad_fr else 0.0")
sub("            if genuine[c]:\n                n_gen += 1", """            if e >= DRIFT_AT:
                if final == truth:
                    post[0] += 1
                if not genuine[c]:
                    post[1] += 1
                    if final == 1:
                        post[2] += 1
            if genuine[c]:
                n_gen += 1""")
sub("m5_sel, sel_count / N_EVAL", "m5_sel, sel_count / N_EVAL, post")
exec(src)
def ci(x): return stats.t.ppf(.975, len(x)-1)*np.std(x, ddof=1)/np.sqrt(len(x))
seeds = range(101, 131)
D = {s: make_seed_data(s) for s in seeds}
N = {s: np.random.default_rng(50000+s).random(N_TOT) for s in seeds}
W_T = np.array([.4, .1, .2, 0, .3])
M = [("CS (tuned)", M_CS), ("Accuracy-only", M_ACC), ("Reputation", M_REP), ("Random", M_RND)]
def run(m, attack=0, pair=None):
    acc, far = [], []
    for s in seeds:
        g, on, dec, rt, keys = D[s]
        if pair is not None:
            dec = dec.copy()
            idx = np.where(~g)[0]; idx = idx[idx >= WARM + DRIFT_AT]
            for v in pair: dec[v, idx] = 1
        post = simulate(m, W_T, THETA, g, on, dec, rt, keys, 0.95, attack, N[s])[-1]
        acc.append(100*post[0]/250); far.append(100*post[2]/max(post[1], 1))
    return np.array(acc), np.array(far)
rows = []
for name, m in M:
    clean = run(m)
    pairs = [run(m, pair=p) for p in itertools.combinations(range(5), 2)]
    mean_pair = (np.mean([p[0] for p in pairs], axis=0), np.mean([p[1] for p in pairs], axis=0))
    worst = min(range(10), key=lambda i: pairs[i][0].mean())
    for label, r in [("none", clean), ("collusion, mean of 10 pairs", mean_pair), ("collusion, worst pair", pairs[worst]),
                     ("M3 errors hidden", run(m, 1)), ("M2 records falsified", run(m, 2))]:
        rows.append(dict(method=name, attack=label, acc=r[0].mean(), acc_ci=ci(r[0]), far=r[1].mean(), far_ci=ci(r[1]),
                         drop=(clean[0]-r[0]).mean(), drop_ci=ci(clean[0]-r[0]) if label != "none" else 0,
                         pair="+".join(f"M{v+1}" for v in list(itertools.combinations(range(5), 2))[worst]) if "worst" in label else ""))
res = pd.DataFrame(rows); res.to_csv('results/attacks.csv', index=False); print(res.round(2).to_string(index=False))
