"""Undervisited Radar v7r: rank the next Roblox breakout.

Reads one snapshot, writes the ranked list of at most 10 eligible
games (visits < 25000) likeliest to pass 100000 visits in 30 days.
Pure stdlib, no randomness. Model: 27 S12 features, depth-3 GBM
(12 trees, fitted on the 12 practice snapshots), score =
0.5*P_GBM + 0.5*sigmoid(4*proj_ratio), drift gate 1.08, and a list
rule keeping the top-k by expected checker score (Poisson-binomial).
"""
import glob
import json
import math
import os
import sys

F0 = -3.502284
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}


def med(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def lg(x):
    return math.log(x) if x > 0 else 0.0


def sig(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def features(g, drift):
    """S12 features (27 numbers, tree order)."""
    d = g["daily_visits"]
    V = g["visits"]
    F = g["favorites"]
    S = g["avg_session_min"]
    D = g["days_since_release"]
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    n = len(nz)
    vals = [v for _, v in nz]
    # Spike: max day over 3x the median of the 3 days before it.
    spike = 0.0
    m = 0
    for i in range(len(d)):
        if d[i] > d[m]:
            m = i
    pre = d[max(0, m - 3):m]
    pre_med = med(pre)
    if pre and pre_med > 0 and d[m] > 3.0 * pre_med:
        spike = 1.0
    # Level: median of the last 3 nonzero days; pre-spike days on spike.
    if spike:
        pre_nz = [v for i, v in nz if i < m]
        lev = med(pre_nz[-3:]) if pre_nz else pre_med
    else:
        lev = med(vals[-3:]) if vals else 0.0
    lev_c = lev if lev > 1.0 else 1.0
    # Robust growth (zeroed on spike).
    if spike:
        g7 = 0.0
        g14 = 0.0
    else:
        if len(vals) >= 6:
            g7 = lg(lev_c / (med(vals[-6:-3]) if med(vals[-6:-3]) > 1.0 else 1.0))
        elif len(vals) >= 4:
            g7 = lg(lev_c / (med(vals[:-3]) if med(vals[:-3]) > 1.0 else 1.0))
        else:
            g7 = 0.0
        if len(vals) >= 4:
            g14 = lg(lev_c / (med(vals[:3]) if med(vals[:3]) > 1.0 else 1.0))
        else:
            g14 = 0.0
    need = (100000 - V) / 30.0
    log_lev_need = lg(lev_c / need) if need > 0 else 0.0
    fav = F / V if V > 0 else 0.0
    log_days = lg(D)
    log_vis = lg(V if V > 0 else 1)
    lev_g = lev * g7
    fav_g = fav * g7
    # Duration: longest run of non-decreasing nonzero days.
    dur = 0
    run = 0
    prev = None
    for v in vals:
        if prev is None or v >= prev:
            run += 1
        else:
            run = 1
        if run > dur:
            dur = run
        prev = v
    # Consistency: share of adjacent pairs that do not decline.
    if len(vals) >= 2:
        cons = sum(1 for a, b in zip(vals, vals[1:]) if b >= a) / (len(vals) - 1)
    else:
        cons = 1.0
    # Log-linear slope of log(daily) on day index (nonzero days).
    if spike or n < 2:
        slope = 0.0
        r2 = 0.0
        sxx = 0.0
        sse = 0.0
    else:
        xs = [float(i) for i, _ in nz]
        ys = [math.log(v) for _, v in nz]
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        syy = sum((y - my) ** 2 for y in ys)
        slope = sxy / sxx if sxx > 0 else 0.0
        r2 = (sxy * sxy / (sxx * syy)) if sxx > 0 and syy > 0 else 0.0
        sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))

    def avg(sl):
        # Mean daily visits over the next 30 days under exponential
        # growth at slope sl from level lev (limit lev when sl ~ 0).
        if abs(sl) < 1e-12:
            return lev_c
        e = 30.0 * sl
        if e > 50.0:
            e = 50.0
        elif e < -50.0:
            e = -50.0
        return lev_c * (math.exp(e) - 1.0) / e

    def logproj_total(sl):
        return lg((V if V > 0 else 0) + 30.0 * avg(sl))

    sl_shrunk = slope * n / (n + 8.0)
    logproj = logproj_total(slope)
    sl_s8 = slope * r2 * n / (n + 8.0)
    logproj_s8 = logproj_total(sl_s8)
    logfav = lg(F + 1)
    hist = lg((V + 1) / lev_c)
    # LCB slope: slope minus t-critical * standard error (df = n-2).
    if spike:
        sl_lcb = 0.0
    elif n >= 3:
        df = n - 2
        if sxx > 0 and df > 0:
            se = math.sqrt(sse / df / sxx)
            sl_lcb = slope - T_CRIT.get(df, 2.179) * se
        else:
            sl_lcb = slope
    else:
        sl_lcb = -1.0
    lp_lcb = logproj_total(sl_lcb)
    # t-statistic of the slope.
    if spike:
        sl_t = 0.0
    elif n >= 3:
        df = n - 2
        if sxx > 0 and df > 0:
            se = math.sqrt(sse / df / sxx)
            sl_t = slope / se if se > 0 else 0.0
            if sl_t > 50.0:
                sl_t = 50.0
            elif sl_t < -50.0:
                sl_t = -50.0
        else:
            sl_t = 0.0
    else:
        sl_t = 0.0
    proj_ratio = lg(((V if V > 0 else 0) + 30.0 * avg(sl_lcb)) / 100000.0)
    return [lev, log_lev_need, g7, g14, spike, fav, S, log_days, log_vis,
            drift, lev_g, fav_g, dur, cons, slope, r2, sl_shrunk, logproj,
            n, sl_s8, logproj_s8, logfav, hist, sl_lcb, lp_lcb, sl_t,
            proj_ratio]

# Gradient-boosted trees, depth 3, fitted on the 12 practice snapshots.
# Each internal node is [feature, threshold, left, right]; a leaf is a
# number. The 12 trees are the split-richest 12 of a 24-tree fit
# (selection rule: most nodes), so the literal stays small.
# Thresholds CEILED to 6 decimals: a cut is a training feature
# value, so a game can sit exactly on it; rounding to nearest
# would drop the cut below it and flip the branch (p05 0.4935
# -> 0.4483 before this fix). Leaves rounded to nearest.
TREES = [
[17,12.074714,[1,-2.045118,[5,0.07651,-0.2203,-0.060811],[14,-0.012287,-0.101053,0.201587]],1.145112],
[20,10.895615,[1,-2.045118,[9,1.476706,-0.217276,-0.068763],[13,0.5,-0.086899,0.171496]],[11,0.012954,0.083306,0.833113]],
[20,10.895615,[1,-2.045118,[5,0.07651,-0.20026,-0.037552],[9,1.138064,-0.090949,0.131607]],[5,0.041909,0.052378,0.506383]],
[20,10.895615,[22,1.512668,0.07102,-0.159108],[21,4.836282,-0.022748,[23,0.084261,0.070997,0.410781]]],
[1,-2.045118,[9,1.476706,-0.182319,[6,15.5,-0.125812,0.13752]],[9,1.0447,-0.121491,[13,0.5,-0.051868,0.323125]]],
[9,1.476706,[11,0.012954,[1,-1.662534,-0.183874,-0.034677],0.088605],[6,13.0,[11,0.012954,-0.101502,0.082207],0.191876]],
[1,-1.662534,[11,0.023311,[5,0.07651,-0.164508,0.035019],0.0805],[13,0.615385,[21,6.289716,-0.09713,0.082102],[9,1.476706,0.014182,0.21508]]],
[5,0.046925,[11,0.012954,-0.133571,0.024453],[13,0.461539,-0.096477,[1,-2.931076,-0.064902,0.158155]]],
[9,1.263167,[0,575.0,-0.15826,-0.009005],[15,0.202756,0.172428,[20,10.895615,-0.128342,0.08082]]],
[6,15.5,[1,-1.662534,-0.135519,[11,0.007752,-0.04897,0.093304]],[9,1.263167,-0.068944,[23,-0.003718,0.193988,0.010952]]],
[9,1.476706,[21,5.517453,-0.117999,[15,0.778472,-0.042857,0.109051]],[15,0.202756,0.124071,[14,0.152812,-0.106698,0.05384]]],
[15,0.202756,[9,1.476706,-0.026561,0.101703],[10,113.226698,[0,575.0,-0.130409,0.002662],[12,5.0,-0.028588,0.082475]]],
]


def eval_tree(node, x):
    if isinstance(node, list):
        if x[node[0]] <= node[1]:
            return eval_tree(node[2], x)
        return eval_tree(node[3], x)
    return node


def gbm_prob(x):
    raw = F0
    for t in TREES:
        raw += eval_tree(t, x)
    return sig(raw)


def pb_dist(probs):
    """Distribution of the breakout count."""
    dist = [1.0]
    for p in probs:
        new = [0.0] * (len(dist) + 1)
        for t, v in enumerate(dist):
            new[t] += v * (1.0 - p)
            new[t + 1] += v * p
        dist = new
    return dist


def rank_games(items):
    """Keep the top-k by expected checker score (items are
    (game_id, final_score), sorted by score, id on ties). The
    checker weights rank i by 1/log2(i+2): numerator is the
    weighted sum w_i*p_i, denominator the cumulative weight
    D(min(max(k,T),10)) under the Poisson-binomial law of T."""
    ranked = sorted(items, key=lambda it: (-it[1], it[0]))
    n = len(ranked)
    if n == 0:
        return []
    w = [1.0 / math.log2(i + 2) for i in range(10)]
    d = [0.0]
    for wi in w:
        d.append(d[-1] + wi)
    dist = pb_dist([p for _, p in ranked])
    best_k = 0
    best_e = 0.0
    for k in range(1, min(10, n) + 1):
        num = sum(w[i] * ranked[i][1] for i in range(k))
        den = 0.0
        for t, pt in enumerate(dist):
            if pt <= 0.0:
                continue
            den += pt * d[min(max(k, t), 10)]
        e = num / den if den > 0 else 0.0
        if e > best_e:
            best_e = e
            best_k = k
    return [gid for gid, _ in ranked[:best_k]]


def solve(snapshot):
    games = snapshot["games"]
    tot_first3 = sum(sum(g["daily_visits"][:3]) for g in games)
    tot_last3 = sum(sum(g["daily_visits"][-3:]) for g in games)
    drift = tot_last3 / tot_first3 if tot_first3 > 0 else 1.0
    if drift < 1.08:
        return []
    items = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g, drift)
        p_gbm = gbm_prob(f)
        final = 0.5 * p_gbm + 0.5 * sig(4.0 * f[26])
        items.append((g["id"], final))
    return rank_games(items)


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_path, out_path = sys.argv[1], None
    else:
        ins = sorted(glob.glob("/input/*.in"))
        if not ins:
            sys.exit("no .in file found in /input")
        in_path = ins[0]
        base = os.path.basename(in_path)
        out_path = os.path.join("/output", base[:-3] + ".out")
        os.makedirs("/output", exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": solve(snapshot)}
    text = json.dumps(answer)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
