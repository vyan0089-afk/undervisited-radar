#!/usr/bin/env python3
"""Undervisited Radar v5 — rank the next Roblox breakout (make.fun).

Reads one snapshot (/input/<id>.in), writes {"ranked": [...]} (max 10
eligible game ids) to /output/<id>.out. Pure Python 3.13 stdlib, no
network, no randomness, deterministic.

Method (re-derived in this session from the design notes): 27 features
per game (spike-robust level, log growth, log-linear slope + R^2,
shrunk slope, 30-day exponential projection, lower-confidence-bound
slope and projection, favorites/session, platform drift); a
gradient-boosted ensemble (24 depth-3 trees, lr 0.25) scores each
eligible game; the final score blends the GBM probability with a
conservative projection signal, 0.5*P + 0.5*sigmoid(4*proj_ratio);
the list is picked by an expected-score rule (Poisson-binomial
denominator) and is empty when the platform drift is below 1.08.
"""
import json
import math
import os
import sys

BASE = -3.5022840716414287
LR = 0.25
BLEND_W = 0.5
BLEND_S = 4.0
DRIFT_GATE = 1.08

# two-sided 95% t-critical values, df = 1..12
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2:
        return float(xs[n // 2])
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def total30(lev, sl):
    """Integral of lev*exp(sl*t) over t = 0..30 (projected 30-day visits)."""
    sl = max(-1.0, min(1.0, sl))
    if abs(sl) < 1e-9:
        return 30.0 * lev
    return lev * (math.exp(30.0 * sl) - 1.0) / sl


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def game_features(g, drift):
    """27 features for one game (S12 set)."""
    d = [float(x) for x in g["daily_visits"]]
    m = len(d)
    V = float(g["visits"])
    F = float(g["favorites"])
    S = float(g["avg_session_min"])
    D = float(g["days_since_release"])
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    nz = [d[i] for i in nz_idx]
    n = len(nz)
    med = median(nz) if nz else 0.0
    # winsorize each day at 3x the nonzero median
    w = [min(x, 3.0 * med) if med > 0 else x for x in d]
    # spike: the max day beats 3x the median of the 3 days before it
    spike = 0.0
    imax = 0
    for i, x in enumerate(d):
        if x > d[imax]:
            imax = i
    pre = d[max(0, imax - 3):imax]
    pre_med = median(pre) if pre else 0.0
    if pre_med > 0 and d[imax] > 3.0 * pre_med:
        spike = 1.0
    if spike:
        # level from the pre-spike days, all growth/slope signals zeroed
        pre_nz = [w[i] for i in range(imax) if d[i] > 0]
        lev = median(pre_nz[-3:]) if pre_nz else med
        g7 = g14 = slope = r2 = sl_shrunk = sl_s8 = sl_t = sl_lcb = 0.0
        dur = cons = 0.0
        logproj = math.log((V + 30.0 * lev) / 100000.0) if lev > 0 else math.log(1.0 / 100000.0)
        logproj_s8 = logproj
        lp_lcb = logproj
        proj_ratio = math.log(max(30.0 * lev, 1.0) / 100000.0)
    else:
        # level: median of the last 3 nonzero winsorized days
        last3 = [w[i] for i in nz_idx[-3:]] if nz_idx else []
        lev = median(last3) if last3 else 0.0
        # 7-day robust growth: recent 3 days vs 3 days a week earlier
        rec = [w[i] for i in range(max(0, m - 3), m) if d[i] > 0]
        pri = [w[i] for i in range(max(0, m - 10), max(1, m - 7)) if d[i] > 0]
        g7 = math.log(median(rec) / median(pri)) if rec and pri and median(pri) > 0 and median(rec) > 0 else 0.0
        # 14-day growth: recent 3 days vs first 3 days
        base = [w[i] for i in range(0, min(3, m)) if d[i] > 0]
        g14 = math.log(median(rec) / median(base)) if rec and base and median(base) > 0 and median(rec) > 0 else 0.0
        # log-linear slope and R^2 over the nonzero days
        slope = r2 = 0.0
        se = 0.0
        if n >= 2:
            xs = [float(i) for i in nz_idx]
            ys = [math.log(w[i] + 1.0) for i in nz_idx]
            mx = sum(xs) / n
            my = sum(ys) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            if sxx > 0:
                slope = sxy / sxx
                sst = sum((y - my) ** 2 for y in ys)
                sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
                r2 = max(0.0, 1.0 - sse / sst) if sst > 0 else 0.0
                if n >= 3 and sse > 0:
                    se = math.sqrt((sse / (n - 2)) / sxx)
        # duration / consistency of the day-over-day growth run
        diffs = []
        for a, b in zip(nz_idx, nz_idx[1:]):
            if b == a + 1:
                diffs.append(math.log(w[b] + 1.0) - math.log(w[a] + 1.0))
        cons = (sum(1 for x in diffs if x > 0) / len(diffs)) if diffs else 0.0
        dur = 0.0
        for x in reversed(diffs):
            if x > 0:
                dur += 1.0
            else:
                break
        sl_shrunk = slope * r2
        sl_s8 = slope * r2 * (n / (n + 8.0)) if n > 0 else 0.0
        logproj = math.log((V + total30(lev, slope)) / 100000.0)
        logproj_s8 = math.log((V + total30(lev, sl_s8)) / 100000.0)
        if n >= 3 and se > 0:
            tc = T_CRIT.get(n - 2, 2.16)
            sl_lcb = slope - tc * se
            sl_t = slope / se
        else:
            sl_lcb = -1.0
            sl_t = 0.0
        lp_lcb = math.log((V + total30(lev, sl_lcb)) / 100000.0)
        proj_ratio = math.log(max(total30(lev, sl_lcb), 1.0) / 100000.0)
    need = (100000.0 - V) / 30.0
    log_lev = math.log(max(lev, 1.0))
    log_lev_need = math.log(max(lev, 1.0) / need) if need > 0 else 0.0
    fav_share = F / max(V, 1.0)
    logfav = math.log(F + 1.0)
    hist = math.log((V + 1.0) / max(lev, 1.0))
    return [log_lev, log_lev_need, g7, g14, spike, fav_share, S,
            math.log(D), math.log(V + 1.0), drift,
            log_lev_need * g7, fav_share * g7,
            dur, cons, slope, r2, sl_shrunk, logproj, float(n),
            sl_s8, logproj_s8, logfav, hist,
            sl_lcb, lp_lcb, sl_t, proj_ratio]


def snapshot_drift(snap):
    num = sum(sum(g["daily_visits"][-3:]) for g in snap["games"])
    den = sum(sum(g["daily_visits"][:3]) for g in snap["games"])
    return (num / den) if den > 0 else 1.0


def wgt(i):
    return 1.0 / math.log2(i + 1)


def poisson_ge(probs, kmax=10):
    """P(T >= i) for i = 1..kmax over all eligible games' probabilities."""
    dp = [0.0] * (kmax + 2)
    dp[0] = 1.0
    for p in probs:
        ndp = [0.0] * (kmax + 2)
        for t in range(kmax + 2):
            if dp[t] == 0.0:
                continue
            if t <= kmax:
                ndp[t] += dp[t] * (1.0 - p)
                nt = t + 1
                if nt > kmax:
                    nt = kmax + 1
                ndp[nt] += dp[t] * p
            else:
                ndp[t] += dp[t]
        dp = ndp
    out = []
    for i in range(1, kmax + 1):
        out.append(sum(dp[i:kmax + 1]) + dp[kmax + 1])
    return out


def choose_list(scored, drift):
    """scored: [(p_final, id)] sorted desc. Returns the ranked ids."""
    if drift < DRIFT_GATE or not scored:
        return []
    probs = [p for p, _ in scored]
    pge = poisson_ge(probs)
    best_k, best_s = 0, 0.0
    num = 0.0
    for k in range(1, min(10, len(scored)) + 1):
        p, _ = scored[k - 1]
        num += p * wgt(k)
        den = sum(wgt(i + 1) for i in range(k))
        for i in range(k, 10):
            den += wgt(i + 1) * pge[i]
        s = num / den if den > 0 else 0.0
        if s > best_s:
            best_s, best_k = s, k
    return [gid for _, gid in scored[:best_k]] if best_k > 0 else []

# Fitted trees (24 depth-3 trees; each node [feature, threshold, left, right],
# leaves are log-odds values; thresholds are bin cut points, compared strict).
TREES = [
  [17, 0.5204790586582602, [0, 6.264349737664666, [9, 1.4814456225134665, -0.8977204521402037, -0.32309418180132443], 0.4215863286616458], 4.672375310102809],
  [20, -0.6286113983848771, [0, 6.264349737664666, [9, 1.4814456225134665, -0.8721106375486596, -0.28884630593599525], 0.3841409328290412], [11, 0.019104076161649032, 0.2754421222827566, 3.14978004316271]],
  [20, -0.6286113983848771, [0, 6.264349737664666, [6, 16.75, -0.8411693504523368, -0.2391956859203613], 0.3086322309989718], [5, 0.0420425407249269, 0.09004493770982167, 2.125272327977205]],
  [17, 0.5204790586582602, [23, -0.3285607356547726, 0.395846796893573, [9, 1.7122012818707026, -0.7143410629143598, -0.12148781233224706]], [21, 5.0466405620843915, [5, 0.03383765674613853, -0.24004445849257983, 0.2387500249661438], 1.649126828131333]],
  [1, -2.6688356750798627, [5, 0.07665413054475459, -0.7516207746599608, -0.0926646843450252], [9, 1.2842962906505897, [9, 1.0913813148344036, -0.5807569948017532, 0.04757744659064026], [5, 0.047057432573407706, 0.11029274778348218, 1.4257349366802012]]],
  [20, -1.121943228157666, [22, 1.519735233188543, 0.19957321946823578, -0.6262222489469945], [9, 1.2338532531203859, -0.19503048151032823, [5, 0.0420425407249269, 0.11149279166302757, 0.9369771872108766]]],
  [1, -2.6688356750798627, [5, 0.07665413054475459, -0.6757710908618724, -0.03178485271612501], [9, 1.4814456225134665, [11, 0.029446285319136525, -0.3447222509037529, 0.4797440761181241], [16, 0.144376499981162, 0.2171620076748204, 1.0453701420100927]]],
  [9, 1.2842962906505897, [21, 6.315356366512189, -0.6425404046793947, -0.024549020529748822], [1, -3.9074536507209254, -0.5044764959262759, [14, -0.010303561041965763, -0.39535162273406194, 0.6967205326502544]]],
  [1, -2.9322750370502026, -0.5455207893770166, [5, 0.047057432573407706, [13, 0.5773809523809523, -0.5029564721819331, 0.055444199180959], [9, 1.3077907279336678, -0.05166564059060159, 0.7193063868796776]]],
  [9, 1.4814456225134665, [0, 6.264349737664666, -0.6401690974937924, [25, 0.7097000661461343, -0.22903838869718146, 0.3339895297764347]], [6, 16.75, [0, 6.415091601823054, -0.3429033809107882, 0.29642308231071945], [10, -1.0248848529329289, 0.12123676043351139, 1.0354521396520462]]],
  [14, -0.010303561041965763, -0.5452154016824162, [22, 4.222146021602512, [15, 0.2058913362759806, 0.9998138324624305, 0.05450264532589653], -0.490651620945395]],
  [9, 1.4814456225134665, [2, 0.7551673643627143, [0, 6.264349737664666, -0.6231441453581933, -0.12345645191941973], 0.30940952681887934], [6, 16.75, [16, 0.144376499981162, -0.3460962801337963, 0.25889206194869646], [23, -0.00354229298525348298525348, 0.9870996574656286, 0.00905623781084076]]],
  [5, 0.047057432573407706, [0, 6.092439826061417, -0.5477500033653664, [18, 13.5, -0.2374102402543025, 0.22128151640007332]], [19, -0.0011855999112331003, -0.3465309471176389, [9, 1.2338532531203859, -0.203625928798877, 0.46051248732969174]]],
  [9, 1.0913813148344036, -0.5419345471839692, [22, 3.988685271532976, [15, 0.2058913362759806, 0.8565890226847164, -0.0094350643628223849], -0.43868155553494415]],
  [14, -0.010303561041965763, -0.45527814054318533, [5, 0.025519371640943905, -0.3367774051322309, [0, 6.264349737664666, -0.061794849981409404, 0.40309947091821613]]],
  [9, 1.4814456225134665, [21, 5.566432455541895, -0.4948363307422861, [15, 0.7910160073323613, -0.23007601733839453, 0.36613690691990125]], [15, 0.2058913362759806, 0.5754710646520844, [16, 0.144376499981162, -0.5108230874605945, 0.37248812876569803]]],
  [9, 1.0913813148344036, -0.48356943844999806, [0, 6.579250247502998, [5, 0.07665413054475459, -0.2956268833181359, 0.27987955847118684], [6, 12.45, -0.11273344977040299, 0.5409779506098423]]],
  [22, 4.222146021602512, [15, 0.2058913362759806, [6, 16.75, 0.010118811101302614, 0.7341812599623017], [19, 0.03963825130303994, -0.5045749547697982, 0.14151456534952497]], -0.4565557530002764],
  [22, 3.988685271532976, [15, 0.2058913362759806, [24, -2.9294709894045186, 0.6528561961712703, -0.0083458358700211378], [19, 0.03963825130303994, -0.44156877112850346, 0.11202680239249121]], -0.4012547570102499],
  [5, 0.047057432573407706, [21, 5.0466405620843915, -0.3968698216733566, 0.0837726071374697], [21, 6.489203776493559, [15, 0.2058913362759806, 0.5265333148189754, 0.023011126658921764], -0.18137563390046343]],
  [25, 0.7097000661461343, [24, -2.9294709894045186, [16, 1.1600381557212431e-05, 0.47106578921331116, -0.3201431886700409], -0.5746968354161849], [21, 5.0466405620843915, -0.27941845652671543, 0.3730206212264844]],
  [9, 1.4814456225134665, [21, 5.566432455541895, -0.43092683341890425, 0.09722725647903938], [6, 16.75, [26, -0.923373998460514, -0.292186311698988, 0.16124386981982508], [23, -0.00354229, 0.5873142941874803, -0.10578719595184809]]],
  [0, 4.439701395426722, -0.3680909187728405, [9, 1.4814456225134665, [0, 6.264349737664666, -0.3948711984703276, 0.0532419304141267], [24, -2.493123422548485, 0.5405279752837283, 0.0063191583338058042]]],
  [25, 0.7097000661461343, [8, 7.340186624765474, 0.235950985082764, -0.4302560865729121], [21, 5.0466405620843915, -0.23277613024446348, 0.2877535537483449]],
]


def apply_tree(tree, row):
    while isinstance(tree, list):
        f, thr, l, r = tree
        tree = l if row[f] < thr else r
    return tree


def predict_case(snap):
    drift = snapshot_drift(snap)
    scored = []
    for g in snap["games"]:
        if g["visits"] >= 25000:
            continue
        f = game_features(g, drift)
        lo = BASE
        for t in TREES:
            lo += LR * apply_tree(t, f)
        p = sigmoid(lo)
        fin = BLEND_W * p + (1.0 - BLEND_W) * sigmoid(BLEND_S * f[26])
        scored.append((fin, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return choose_list(scored, drift)


def main():
    if len(sys.argv) >= 3:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        name = ins[0]
        inp = os.path.join("/input", name)
        outp = os.path.join("/output", name[:-3] + ".out")
        os.makedirs("/output", exist_ok=True)
    with open(inp) as fh:
        snap = json.load(fh)
    ranked = predict_case(snap)
    with open(outp, "w") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
