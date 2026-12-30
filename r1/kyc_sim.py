"""
Objective 1 simulator: Contribution-Score (CS) validator selection vs baselines.

Follows the Step 1 experiment specification:
  * 5 validators with conflicting strengths (M1..M5), M5 degrades after eval case 250
  * 90% genuine / 10% fraudulent customers
  * 50 warm-up cases (all online validators work every case) + 500 evaluation cases
  * k = 3 validators per case, majority (2-of-3) decision
  * all methods share identical random draws per seed (paired comparison)
"""
import numpy as np
from numba import njit

V = 5            # validators
K = 3            # validators chosen per case
W = 50           # rolling window of tasks (VA, FRR, RT stats)
T = 168          # heartbeat window for availability
WARM = 50
N_EVAL = 500
N_TOT = WARM + N_EVAL
DRIFT_AT = 250   # evaluation-case index at which M5 degrades
P_GENUINE = 0.90
THETA = 0.40

NAMES = ["M1 Balanced", "M2 Accurate-slow", "M3 Fast-sloppy", "M4 Often-offline", "M5 Degrades"]

# profile: target overall accuracy under the 90/10 mix, false-reject rate (genuine wrongly rejected),
# mean response time (simulated s), response-time sd, uptime
ACC = np.array([0.92, 0.98, 0.85, 0.95, 0.95])
FR = np.array([0.04, 0.01, 0.10, 0.03, 0.03])
MU = np.array([1.2, 3.0, 0.6, 1.0, 1.5])
SD = np.array([0.2, 0.5, 0.1, 0.2, 0.3])
UP = np.array([0.97, 0.95, 0.97, 0.70, 0.95])
# False-accept rate (fraud accepted) derived so overall accuracy matches the target:
#   1 - acc = P_GENUINE*FR + (1-P_GENUINE)*FA
FA = (1 - ACC - P_GENUINE * FR) / (1 - P_GENUINE)
# M5 after degradation: accuracy 0.75. Spec said FR 0.12, but with a 90/10 mix that would need FA > 1
# (infeasible), so FR after drift is set to 0.20 (FA = 0.70). See README / report.
ACC_D = 0.75
FR_D = 0.20
FA_D = (1 - ACC_D - P_GENUINE * FR_D) / (1 - P_GENUINE)

METHODS = ["CS", "Random", "Round-robin", "Accuracy-only", "Latency-only",
           "Availability-only", "Two-metric (acc+speed)", "Reputation (decayed)"]
M_CS, M_RND, M_RR, M_ACC, M_LAT, M_AV, M_TWO, M_REP = range(8)

DEFAULT_W = np.array([0.35, 0.20, 0.15, 0.15, 0.15])  # VA, NRT, TC, AV, FRR_Score


def make_seed_data(seed):
    """Pre-generate every random draw for one seed (shared by all methods)."""
    rng = np.random.default_rng(seed)
    genuine = rng.random(N_TOT) < P_GENUINE
    online = rng.random((V, N_TOT)) < UP[:, None]
    u = rng.random((V, N_TOT))
    z = rng.standard_normal((V, N_TOT))
    keys = rng.random((V, N_TOT))
    s_ln = np.sqrt(np.log(1 + (SD / MU) ** 2))
    m_ln = np.log(MU) - s_ln ** 2 / 2
    rt = np.exp(m_ln[:, None] + s_ln[:, None] * z)
    # decisions: 1 = approve, 0 = reject
    fr = np.repeat(FR[:, None], N_TOT, axis=1)
    fa = np.repeat(FA[:, None], N_TOT, axis=1)
    fr[4, WARM + DRIFT_AT:] = FR_D
    fa[4, WARM + DRIFT_AT:] = FA_D
    dec = np.where(genuine[None, :], (u >= fr).astype(np.int64), (u < fa).astype(np.int64))
    return genuine, online, dec, rt, keys


@njit(cache=True)
def _scores(cnt, ptr, c_buf, fr_buf, g_buf, rt_buf, hb_buf, hb_cnt, hb_ptr, out):
    """out[v, 0..4] = VA, NRT, TC, AV, FRR_Score  (all in [0,1], higher is better)."""
    mean_rt = np.zeros(V)
    for v in range(V):
        n = cnt[v]
        if n == 0:
            out[v, 0] = 0.5
            mean_rt[v] = 1.0
            out[v, 2] = 0.5
            out[v, 4] = 1.0
        else:
            sc = 0.0
            sg = 0.0
            sf = 0.0
            sr = 0.0
            for i in range(n):
                sc += c_buf[v, i]
                sg += g_buf[v, i]
                sf += fr_buf[v, i]
                sr += rt_buf[v, i]
            out[v, 0] = sc / n
            m = sr / n
            mean_rt[v] = m
            ss = 0.0
            for i in range(n):
                d = rt_buf[v, i] - m
                ss += d * d
            sd = np.sqrt(ss / n)
            cov = sd / m if m > 0 else 0.0
            out[v, 2] = 1.0 - min(1.0, cov)
            out[v, 4] = 1.0 - (sf / sg if sg > 0 else 0.0)
        hn = hb_cnt[v]
        if hn == 0:
            out[v, 3] = 1.0
        else:
            sh = 0.0
            for i in range(hn):
                sh += hb_buf[v, i]
            out[v, 3] = sh / hn
    lo = mean_rt.min()
    hi = mean_rt.max()
    for v in range(V):
        if hi - lo < 1e-12:
            out[v, 1] = 0.5
        else:
            out[v, 1] = 1.0 - (mean_rt[v] - lo) / (hi - lo)
    return mean_rt


@njit(cache=True)
def simulate(method, w, theta, genuine, online, dec, rt, keys, rep_decay):
    """Run one seed with one selection method. Returns metrics + M5 selection trace."""
    c_buf = np.zeros((V, W))
    fr_buf = np.zeros((V, W))
    g_buf = np.zeros((V, W))
    rt_buf = np.zeros((V, W))
    cnt = np.zeros(V, dtype=np.int64)
    ptr = np.zeros(V, dtype=np.int64)
    hb_buf = np.zeros((V, T))
    hb_cnt = np.zeros(V, dtype=np.int64)
    hb_ptr = np.zeros(V, dtype=np.int64)
    rep_s = np.zeros(V)
    rep_n = np.zeros(V)
    sc = np.zeros((V, 5))
    rr_ptr = 0

    n_correct = 0
    n_unres = 0
    n_gen = 0
    n_gen_rej = 0
    n_fraud = 0
    n_fraud_acc = 0
    t_sum = 0.0
    t_n = 0
    m5_sel = np.zeros(N_EVAL, dtype=np.int64)
    sel_count = np.zeros(V)

    for c in range(N_TOT):
        # heartbeats observed for every validator, every case
        for v in range(V):
            val = 1.0 if online[v, c] else 0.0
            p = hb_ptr[v]
            hb_buf[v, p] = val
            hb_ptr[v] = (p + 1) % T
            if hb_cnt[v] < T:
                hb_cnt[v] += 1

        chosen = np.full(K, -1, dtype=np.int64)
        nchosen = 0
        if c < WARM:
            # warm-up: every online validator performs the task (builds records)
            pass
        else:
            _scores(cnt, ptr, c_buf, fr_buf, g_buf, rt_buf, hb_buf, hb_cnt, hb_ptr, sc)
            val = np.full(V, -1e9)
            if method == M_RR:
                tries = 0
                idx = rr_ptr
                last = rr_ptr
                while tries < V and nchosen < K:
                    if online[idx, c]:
                        chosen[nchosen] = idx
                        nchosen += 1
                        last = idx
                    idx = (idx + 1) % V
                    tries += 1
                rr_ptr = (last + 1) % V
            else:
                for v in range(V):
                    if not online[v, c]:
                        continue
                    if method == M_CS:
                        cs = 0.0
                        for j in range(5):
                            cs += w[j] * sc[v, j]
                        val[v] = cs + (10.0 if cs >= theta else 0.0)
                    elif method == M_RND:
                        val[v] = keys[v, c]
                    elif method == M_ACC:
                        val[v] = sc[v, 0]
                    elif method == M_LAT:
                        val[v] = sc[v, 1]       # NRT is monotone in -mean response time
                    elif method == M_AV:
                        val[v] = sc[v, 3]
                    elif method == M_TWO:
                        val[v] = 0.65 * sc[v, 0] + 0.35 * sc[v, 1]
                    else:  # reputation
                        val[v] = (rep_s[v] + 1.0) / (rep_n[v] + 2.0)
                    if method != M_RND:
                        val[v] += 1e-9 * keys[v, c]
                for _ in range(K):
                    best = -1
                    bv = -1e8
                    for v in range(V):
                        if online[v, c] and val[v] > bv:
                            already = False
                            for q in range(nchosen):
                                if chosen[q] == v:
                                    already = True
                            if not already:
                                bv = val[v]
                                best = v
                    if best >= 0:
                        chosen[nchosen] = best
                        nchosen += 1

        # which validators actually perform the task
        if c < WARM:
            performers = np.full(V, -1, dtype=np.int64)
            npf = 0
            for v in range(V):
                if online[v, c]:
                    performers[npf] = v
                    npf += 1
        else:
            performers = chosen
            npf = nchosen

        truth = 1 if genuine[c] else 0
        # record performance of performers (ground truth known after the case)
        for q in range(npf):
            v = performers[q]
            d = dec[v, c]
            correct = 1.0 if d == truth else 0.0
            p = ptr[v]
            c_buf[v, p] = correct
            g_buf[v, p] = 1.0 if genuine[c] else 0.0
            fr_buf[v, p] = 1.0 if (genuine[c] and d == 0) else 0.0
            rt_buf[v, p] = rt[v, c]
            ptr[v] = (p + 1) % W
            if cnt[v] < W:
                cnt[v] += 1
            rep_s[v] = rep_decay * rep_s[v] + correct
            rep_n[v] = rep_decay * rep_n[v] + 1.0

        if c >= WARM:
            e = c - WARM
            for q in range(nchosen):
                sel_count[chosen[q]] += 1
                if chosen[q] == 4:
                    m5_sel[e] = 1
            # majority decision
            final = -1
            tdec = 0.0
            if nchosen >= 3:
                votes1 = 0
                for q in range(3):
                    votes1 += dec[chosen[q], c]
                final = 1 if votes1 >= 2 else 0
                ts = np.zeros(3)
                m = 0
                for q in range(3):
                    if dec[chosen[q], c] == final:
                        ts[m] = rt[chosen[q], c]
                        m += 1
                tsorted = np.sort(ts[:m])
                tdec = tsorted[1]
            elif nchosen == 2:
                if dec[chosen[0], c] == dec[chosen[1], c]:
                    final = dec[chosen[0], c]
                    tdec = max(rt[chosen[0], c], rt[chosen[1], c])
            if final < 0:
                n_unres += 1
            else:
                t_sum += tdec
                t_n += 1
                if final == truth:
                    n_correct += 1
            if genuine[c]:
                n_gen += 1
                if final == 0:
                    n_gen_rej += 1
            else:
                n_fraud += 1
                if final == 1:
                    n_fraud_acc += 1

    acc = n_correct / N_EVAL
    frr = n_gen_rej / n_gen if n_gen > 0 else 0.0
    far = n_fraud_acc / n_fraud if n_fraud > 0 else 0.0
    mdt = t_sum / t_n if t_n > 0 else 0.0
    return acc, frr, far, mdt, n_unres / N_EVAL, m5_sel, sel_count / N_EVAL


def recovery_time(m5_sel, run=20):
    """Cases after the drift until M5 is not selected for `run` consecutive cases (censored at 250)."""
    post = m5_sel[DRIFT_AT:]
    for t in range(0, len(post) - run + 1):
        if post[t:t + run].sum() == 0:
            return t
    return len(post)  # never stopped (censored)


def weight_grid(step=0.1):
    n = int(round(1 / step))
    out = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    e = n - a - b - c - d
                    out.append([a / n, b / n, c / n, d / n, e / n])
    return np.array(out)
