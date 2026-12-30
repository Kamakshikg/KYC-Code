"""
Round 2 simulator (see SPEC_round2.md).
Extends Round 1 with: delayed + noisy correctness feedback, task abandonment, erratic response times,
and an adaptive (exponentially decayed) statistics mode.
"""
import numpy as np
from numba import njit

V = 5
K = 3
WMAX = 50
T = 168
WARM = 50
N_EVAL = 500
N_TOT = WARM + N_EVAL
DRIFT_AT = 250
THETA = 0.40
DEG = 4                      # index of the validator that degrades (also used as the 'M5' trace)

METHODS = ["CS", "Random", "Round-robin", "Accuracy-only", "Latency-only",
           "Availability-only", "Two-metric (acc+speed)", "Reputation (decayed)"]
M_CS, M_RND, M_RR, M_ACC, M_LAT, M_AV, M_TWO, M_REP = range(8)
DEFAULT_W = np.array([0.35, 0.20, 0.15, 0.15, 0.15])
R1_TUNED_W = np.array([0.4, 0.1, 0.2, 0.0, 0.3])

# ----------------------------- scenario definitions -----------------------------
def _base():
    return dict(
        p_genuine=0.97,
        fr=np.array([0.03, 0.01, 0.08, 0.02, 0.02]),
        fa=np.array([0.10, 0.04, 0.30, 0.08, 0.08]),
        mu=np.array([1.2, 3.0, 0.6, 1.0, 1.5]),
        sd=np.array([0.25, 0.5, 0.1, 0.2, 0.3]),
        up=np.array([0.97, 0.95, 0.97, 0.70, 0.95]),
        fr_post=0.10, fa_post=0.35,
        abandon_scale=0.0, delay=0, noise=0.0)

SCENARIOS = {}
SCENARIOS["R1"] = _base()
s = _base(); s["delay"] = 40; s["noise"] = 0.10; SCENARIOS["R2"] = s
s = _base()
s["sd"] = s["sd"].copy(); s["sd"][0] = 1.8
s["up"] = s["up"].copy(); s["up"][1] = 0.88; s["up"][4] = 0.85
s["abandon_scale"] = 0.5
SCENARIOS["R3"] = s
SCEN_NAMES = ["R1", "R2", "R3"]


def make_seed_data(seed, scn):
    rng = np.random.default_rng(seed)
    p = SCENARIOS[scn]
    genuine = rng.random(N_TOT) < p["p_genuine"]
    noise_flip = rng.random(N_TOT) < p["noise"]
    online = rng.random((V, N_TOT)) < p["up"][:, None]
    u = rng.random((V, N_TOT))
    z = rng.standard_normal((V, N_TOT))
    keys = rng.random((V, N_TOT))
    au = rng.random((V, N_TOT))
    abandon = au < (p["abandon_scale"] * (1 - p["up"]))[:, None]
    s_ln = np.sqrt(np.log(1 + (p["sd"] / p["mu"]) ** 2))
    m_ln = np.log(p["mu"]) - s_ln ** 2 / 2
    rt = np.exp(m_ln[:, None] + s_ln[:, None] * z)
    fr = np.repeat(p["fr"][:, None], N_TOT, axis=1)
    fa = np.repeat(p["fa"][:, None], N_TOT, axis=1)
    fr[DEG, WARM + DRIFT_AT:] = p["fr_post"]
    fa[DEG, WARM + DRIFT_AT:] = p["fa_post"]
    dec = np.where(genuine[None, :], (u >= fr).astype(np.int64), (u < fa).astype(np.int64))
    return genuine, noise_flip, online, dec, rt, keys, abandon


@njit(cache=True)
def _scores(stat_mode, win, lam, lab_cnt, c_buf, fr_buf, g_buf, rt_cnt, rt_buf,
            Sc, Sg, Sfr, Sn, Srt, Srt2, Snrt, hb_buf, hb_cnt, out):
    mean_rt = np.zeros(V)
    for v in range(V):
        # ---- label-based: VA, FRR_Score
        if stat_mode == 0:
            n = lab_cnt[v]
            if n == 0:
                out[v, 0] = 0.5
                out[v, 4] = 1.0
            else:
                sc = 0.0
                sg = 0.0
                sf = 0.0
                for i in range(n):
                    sc += c_buf[v, i]
                    sg += g_buf[v, i]
                    sf += fr_buf[v, i]
                out[v, 0] = sc / n
                out[v, 4] = 1.0 - (sf / sg if sg > 0 else 0.0)
        else:
            if Sn[v] <= 1e-9:
                out[v, 0] = 0.5
                out[v, 4] = 1.0
            else:
                out[v, 0] = Sc[v] / Sn[v]
                out[v, 4] = 1.0 - (Sfr[v] / Sg[v] if Sg[v] > 1e-9 else 0.0)
        # ---- timing: mean RT, TC
        if stat_mode == 0:
            n = rt_cnt[v]
            if n == 0:
                mean_rt[v] = 1.0
                out[v, 2] = 0.5
            else:
                sr = 0.0
                for i in range(n):
                    sr += rt_buf[v, i]
                m = sr / n
                ss = 0.0
                for i in range(n):
                    d = rt_buf[v, i] - m
                    ss += d * d
                sd = np.sqrt(ss / n)
                mean_rt[v] = m
                out[v, 2] = 1.0 - min(1.0, sd / m if m > 0 else 0.0)
        else:
            if Snrt[v] <= 1e-9:
                mean_rt[v] = 1.0
                out[v, 2] = 0.5
            else:
                m = Srt[v] / Snrt[v]
                var = Srt2[v] / Snrt[v] - m * m
                if var < 0.0:
                    var = 0.0
                mean_rt[v] = m
                out[v, 2] = 1.0 - min(1.0, np.sqrt(var) / m if m > 0 else 0.0)
        # ---- availability from heartbeats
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


@njit(cache=True)
def simulate(method, w, theta, stat_mode, lam, win, delay, rep_decay,
             genuine, noise_flip, online, dec, rt, keys, abandon):
    c_buf = np.zeros((V, WMAX))
    fr_buf = np.zeros((V, WMAX))
    g_buf = np.zeros((V, WMAX))
    lab_cnt = np.zeros(V, dtype=np.int64)
    lab_ptr = np.zeros(V, dtype=np.int64)
    rt_buf = np.zeros((V, WMAX))
    rt_cnt = np.zeros(V, dtype=np.int64)
    rt_ptr = np.zeros(V, dtype=np.int64)
    Sc = np.zeros(V)
    Sg = np.zeros(V)
    Sfr = np.zeros(V)
    Sn = np.zeros(V)
    Srt = np.zeros(V)
    Srt2 = np.zeros(V)
    Snrt = np.zeros(V)
    hb_buf = np.zeros((V, T))
    hb_cnt = np.zeros(V, dtype=np.int64)
    hb_ptr = np.zeros(V, dtype=np.int64)
    rep_s = np.zeros(V)
    rep_n = np.zeros(V)
    resp = np.zeros((V, N_TOT), dtype=np.int64)   # validator responded on this case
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
    deg_sel = np.zeros(N_EVAL, dtype=np.int64)
    sel_count = np.zeros(V)

    for c in range(N_TOT):
        for v in range(V):
            val = 1.0 if online[v, c] else 0.0
            p = hb_ptr[v]
            hb_buf[v, p] = val
            hb_ptr[v] = (p + 1) % T
            if hb_cnt[v] < T:
                hb_cnt[v] += 1

        chosen = np.full(K, -1, dtype=np.int64)
        nchosen = 0
        if c >= WARM:
            _scores(stat_mode, win, lam, lab_cnt, c_buf, fr_buf, g_buf, rt_cnt, rt_buf,
                    Sc, Sg, Sfr, Sn, Srt, Srt2, Snrt, hb_buf, hb_cnt, sc)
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
                        val[v] = sc[v, 1]
                    elif method == M_AV:
                        val[v] = sc[v, 3]
                    elif method == M_TWO:
                        val[v] = 0.65 * sc[v, 0] + 0.35 * sc[v, 1]
                    else:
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

        # performers
        performers = np.full(V, -1, dtype=np.int64)
        npf = 0
        if c < WARM:
            for v in range(V):
                if online[v, c]:
                    performers[npf] = v
                    npf += 1
        else:
            for q in range(nchosen):
                performers[npf] = chosen[q]
                npf += 1

        truth = 1 if genuine[c] else 0
        # responders record timing immediately
        nr = 0
        responders = np.full(V, -1, dtype=np.int64)
        for q in range(npf):
            v = performers[q]
            if abandon[v, c]:
                continue
            responders[nr] = v
            nr += 1
            resp[v, c] = 1
            r = rt[v, c]
            if stat_mode == 0:
                p = rt_ptr[v]
                rt_buf[v, p] = r
                rt_ptr[v] = (p + 1) % win
                if rt_cnt[v] < win:
                    rt_cnt[v] += 1
            else:
                Srt[v] = lam * Srt[v] + r
                Srt2[v] = lam * Srt2[v] + r * r
                Snrt[v] = lam * Snrt[v] + 1.0

        if c >= WARM:
            e = c - WARM
            for q in range(nchosen):
                sel_count[chosen[q]] += 1
                if chosen[q] == DEG:
                    deg_sel[e] = 1
            final = -1
            tdec = 0.0
            # only chosen validators that responded count; responders is subset of chosen here
            if nr >= 3:
                votes1 = 0
                for q in range(3):
                    votes1 += dec[responders[q], c]
                final = 1 if votes1 >= 2 else 0
                ts = np.zeros(3)
                m = 0
                for q in range(3):
                    if dec[responders[q], c] == final:
                        ts[m] = rt[responders[q], c]
                        m += 1
                tsorted = np.sort(ts[:m])
                tdec = tsorted[1]
            elif nr == 2:
                if dec[responders[0], c] == dec[responders[1], c]:
                    final = dec[responders[0], c]
                    tdec = max(rt[responders[0], c], rt[responders[1], c])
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

        # ---- feedback release: labels for case j = c - delay arrive now (noisy)
        j = c - delay
        if j >= 0:
            tobs = 1 if (genuine[j] != noise_flip[j]) else 0
            for v in range(V):
                if resp[v, j] == 1:
                    d = dec[v, j]
                    correct = 1.0 if d == tobs else 0.0
                    gflag = 1.0 if tobs == 1 else 0.0
                    frflag = 1.0 if (tobs == 1 and d == 0) else 0.0
                    if stat_mode == 0:
                        p = lab_ptr[v]
                        c_buf[v, p] = correct
                        g_buf[v, p] = gflag
                        fr_buf[v, p] = frflag
                        lab_ptr[v] = (p + 1) % win
                        if lab_cnt[v] < win:
                            lab_cnt[v] += 1
                    else:
                        Sc[v] = lam * Sc[v] + correct
                        Sg[v] = lam * Sg[v] + gflag
                        Sfr[v] = lam * Sfr[v] + frflag
                        Sn[v] = lam * Sn[v] + 1.0
                    rep_s[v] = rep_decay * rep_s[v] + correct
                    rep_n[v] = rep_decay * rep_n[v] + 1.0

    acc = n_correct / N_EVAL
    frr = n_gen_rej / n_gen if n_gen > 0 else 0.0
    far = n_fraud_acc / n_fraud if n_fraud > 0 else 0.0
    mdt = t_sum / t_n if t_n > 0 else 0.0
    return acc, frr, far, mdt, n_unres / N_EVAL, deg_sel, sel_count / N_EVAL


def recovery_time(sel, run=20):
    post = sel[DRIFT_AT:]
    for t in range(0, len(post) - run + 1):
        if post[t:t + run].sum() == 0:
            return t
    return len(post)


def weight_grid(step=0.1):
    n = int(round(1 / step))
    out = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    out.append([a / n, b / n, c / n, d / n, (n - a - b - c - d) / n])
    return np.array(out)


MODES = {"W50": dict(stat_mode=0, lam=0.95, win=50), "EMA": dict(stat_mode=1, lam=0.95, win=50)}


def run_method(method, w, mode, scn_data, seeds, scn):
    m = MODES[mode]
    p = SCENARIOS[scn]
    out = []
    sels = []
    freq = []
    for s in seeds:
        a, f, fa, t, u, sel, sf = simulate(method, w, THETA, m["stat_mode"], m["lam"], m["win"],
                                           p["delay"], 0.95, *scn_data[s])
        out.append([a, f, fa, t, u])
        sels.append(sel)
        freq.append(sf)
    return np.array(out), np.array(sels), np.array(freq)
