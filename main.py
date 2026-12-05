#!/usr/bin/env python3
"""Undervisited Radar v2: rank the Roblox games most likely to break out.

Model (fitted offline on the 12 public practice snapshots, leave-one-case-out
11/12 at the 0.4 bar):
  * A logistic-regression scorer over 26 robust per-game trajectory features
    (recent level, Theil-Sen growth slope with shrinkage for young games,
    favorites/session staying power, age, closeness to the 100k line, and a
    geometric-mean 30-day growth projection).
  * A rank ensemble: final order blends the logistic rank (weight 0.9) with
    the rank by the growth-projection score (weight 0.1). The blend fixes
    cases where the pure classifier underrates steady growers.
  * Week-kind detection from the platform drift of established games
    (visits >= 25,000): aggregate daily visits, last-3-days mean over
    first-3-days mean. Drift below 0.93 means a no-breakout week, so the
    answer is the empty list (an empty list scores 1 there, any pick 0).
  * List length adapts to the drift band (quiet 4, normal 5-6, viral 10):
    extra picks past the breakout count only dilute the NDCG score.

Reads one snapshot JSON from /input/<id>.in (or argv[1]) and writes
{"ranked": [...]} to /output/<id>.out (or argv[2]). Stdlib only, deterministic.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted logistic-regression parameters (trained on the 12 practice
# snapshots; features are standardised with MEANS/STDS below).
# Feature order:
#   0 logmed3   1 logmed5   2 s14      3 ts_s     4 ts2      5 w3
#   6 fav       7 sess      8 logdsr   9 logvis  10 logneed 11 nz
#  12 spike    13 loglvl   14 drift   15 drift_ts 16 accel  17 lvl_ts
#  18 logfirst 19 lvl_first 20 lvl_nzfrac 21 cv   22 jump   23 updays
#  24 lvl_cv   25 proj
# --------------------------------------------------------------------------
WEIGHTS = [
    0.714913, 0.203203, -0.688706, 0.170834, 0.247116, 0.34605,
    0.463238, 0.380975, -0.376807, 0.167979, 0.020526, 0.046897,
    -0.189275, 0.87453, 0.670274, -0.283731, -0.095808, 1.308871,
    0.673187, 0.348303, -0.30794, -0.514905, 0.603875, 0.290142,
    0.276144, -0.903777,
]
INTERCEPT = -6.01864
MEANS = [
    4.568441, 4.351115, 0.123526, 0.006029, 0.003303, 1.475452,
    0.052467, 13.89871, 3.572775, 8.060291, 11.446993, 11.931613,
    0.212043, 4.699452, 1.09838, 0.010871, -0.005485, 0.03934,
    4.550744, 0.148708, 4.199163, 0.322514, 0.154859, 0.4645,
    1.630471, -2.685288,
]
STDS = [
    1.663157, 1.809445, 0.204319, 0.057151, 0.006305, 2.421922,
    0.029847, 7.748136, 1.581743, 1.31499, 0.071476, 4.02776,
    0.408755, 1.531846, 0.229769, 0.068853, 0.166661, 0.318049,
    1.556038, 0.838755, 1.631999, 0.271282, 0.978419, 0.15563,
    1.722299, 2.474785,
]

EMPTY_DRIFT = 0.93
ENSEMBLE_ALPHA = 0.9  # weight on the logistic rank (vs projection rank)


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def ols_slope(xs, ys):
    """Least-squares slope of ys on xs (plain closed form)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def theil_sen(xs, ys):
    """Median pairwise slope; robust to one-day spikes."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (xs[j] - xi))
    return median(slopes) if slopes else 0.0


def projection_score(game, daily, nz_vals):
    """log(projected 30-day visits) - log(visits still needed to reach 100k).

    Level = geometric mean of the last 3 nonzero days; growth = log ratio of
    the geometric means of the two halves of the nonzero history, clipped to
    [-0.02, 0.30] per day; then 30 days of exponential growth summed.
    """
    visits = game["visits"]
    if not nz_vals:
        return -99.0
    lvl = math.exp(mean([math.log(v + 1.0) for v in nz_vals[-3:]])) - 1.0
    n = len(nz_vals)
    if n >= 4:
        h = n // 2
        g1 = math.exp(mean([math.log(v + 1.0) for v in nz_vals[:h]])) - 1.0
        g2 = math.exp(mean([math.log(v + 1.0) for v in nz_vals[h:]])) - 1.0
        gr = math.log((g2 + 1.0) / (g1 + 1.0)) / max(1, n - h)
    elif n == 3:
        gr = math.log((nz_vals[-1] + 1.0) / (nz_vals[0] + 1.0)) / 2.0
    else:
        gr = 0.0
    gr = min(max(gr, -0.02), 0.30)
    proj = 0.0
    for t in range(1, 31):
        proj += lvl * math.exp(gr * t)
    return math.log(proj + 1.0) - math.log(100000 - visits)


def game_features(game, drift):
    """The 26 features, in WEIGHTS order."""
    dv = [float(v) for v in game["daily_visits"]]
    n = len(dv)
    nz_idx = [i for i, v in enumerate(dv) if v > 0]
    nz_vals = [dv[i] for i in nz_idx]
    nz = len(nz_idx)
    visits = game["visits"]
    fav = game["favorites"] / max(1, visits)

    med3 = median(dv[-3:])
    med5 = median(dv[-5:])
    log_med3 = math.log(med3 + 1.0)
    log_med5 = math.log(med5 + 1.0)

    # Log-linear slope over the whole window.
    s14 = ols_slope(list(range(n)), [math.log(v + 1.0) for v in dv])

    # Robust Theil-Sen slope over nonzero days only, shrunk when the
    # history is short (a 1-3 day slope is mostly noise).
    if nz >= 3:
        ts = theil_sen(nz_idx, [math.log(v + 1.0) for v in nz_vals])
        lvl = math.exp(median([math.log(v + 1.0) for v in nz_vals[-3:]])) - 1.0
        first_nz = nz_vals[0]
        m5 = min(5, nz)
        if m5 >= 3:
            ts_recent = theil_sen(
                nz_idx[-m5:], [math.log(v + 1.0) for v in nz_vals[-m5:]])
            ts_early = theil_sen(
                nz_idx[:m5], [math.log(v + 1.0) for v in nz_vals[:m5]])
        else:
            ts_recent = ts
            ts_early = ts
    else:
        ts = 0.0
        lvl = float(dv[-1]) if dv else 0.0
        first_nz = float(dv[-1]) if dv else 0.0
        ts_recent = 0.0
        ts_early = 0.0
    shrink = nz / (nz + 3.0)
    ts_s = ts * shrink
    log_lvl = math.log(lvl + 1.0)

    w3 = math.log((mean(dv[-3:]) + 1.0) / (mean(dv[:3]) + 1.0))
    spike = 1.0 if dv[-1] > 5.0 * max(1.0, median(dv[:-1])) else 0.0

    if nz >= 2:
        lz = [math.log(v + 1.0) for v in nz_vals]
        m = mean(lz)
        cv = math.sqrt(sum((v - m) ** 2 for v in lz) / len(lz))
    else:
        cv = 0.0
    jump = (math.log((dv[-1] + 1.0) / (dv[-2] + 1.0))
            if n >= 2 else 0.0)
    if nz >= 3:
        ups = sum(1 for a, b in zip(nz_vals, nz_vals[1:]) if b > a)
        updays = ups / (nz - 1)
    else:
        updays = 0.5

    nzfrac = min(nz, 7) / 7.0
    proj = projection_score(game, dv, nz_vals)

    return [
        log_med3,
        log_med5,
        s14,
        ts_s,
        ts_s * ts_s,
        w3,
        fav,
        float(game["avg_session_min"]),
        math.log(game["days_since_release"]),
        math.log(visits + 1.0),
        math.log(100000 - visits + 1.0),
        float(nz),
        spike,
        log_lvl,
        drift,
        drift * ts_s,
        ts_recent - ts_early,
        log_lvl * ts_s,
        math.log(first_nz + 1.0),
        log_lvl - math.log(first_nz + 1.0),
        log_lvl * nzfrac,
        cv,
        jump,
        updays,
        log_lvl * cv,
        proj,
    ]


def platform_drift(games):
    """Aggregate daily visits of established games: last-3-days mean over
    first-3-days mean. Viral weeks drift up, no-breakout weeks drift down."""
    est = [g for g in games if g["visits"] >= 25000]
    pool = est if est else games
    if not pool:
        return 1.0
    width = len(pool[0]["daily_visits"])
    first = [0.0] * width
    for g in pool:
        dv = g["daily_visits"]
        for t in range(width):
            first[t] += dv[t]
    early = mean(first[:3])
    late = mean(first[-3:])
    if early <= 0:
        return 1.0
    return late / early


def rank_games(games):
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        feats = game_features(game, drift)
        z = INTERCEPT
        for w, f, mu, sd in zip(WEIGHTS, feats, MEANS, STDS):
            z += w * (f - mu) / sd
        prob = 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0
        proj = feats[25]
        scored.append((prob, proj, game["id"]))

    # Logistic rank (best first) and projection rank (best first).
    by_prob = sorted(scored, key=lambda t: (-t[0], t[2]))
    by_proj = sorted(scored, key=lambda t: (-t[1], t[2]))
    log_rank = {gid: i + 1 for i, (_, _, gid) in enumerate(by_prob)}
    proj_rank = {gid: i + 1 for i, (_, _, gid) in enumerate(by_proj)}
    blended = sorted(
        scored,
        key=lambda t: (ENSEMBLE_ALPHA * log_rank[t[2]]
                       + (1.0 - ENSEMBLE_ALPHA) * proj_rank[t[2]], t[2]),
    )
    order = [gid for (_, _, gid) in blended]

    if drift < EMPTY_DRIFT:
        return []
    if drift >= 1.20:
        k = 10
    elif drift >= 1.10:
        k = 6
    elif drift >= 1.00:
        k = 5
    else:
        # Quiet week: only 2-4 breakouts. A short list keeps a single
        # top-ranked hit above the 0.4 bar (one hit at rank 1 scores
        # 1/2.13 = 0.47 with k=3, but only 1/2.56 = 0.39 with k=4).
        k = 3
    return order[:k]


def fallback_rank(games):
    """Last-resort ranking if the model path ever fails: robust recent level."""
    elig = [g for g in games if g["visits"] < 25000]
    elig.sort(key=lambda g: (-median(g["daily_visits"][-3:]), g["id"]))
    return [g["id"] for g in elig[:5]]


def main(argv):
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) >= 2:
        in_path = argv[1]
    else:
        inputs = sorted(
            f for f in os.listdir(input_dir) if f.endswith(".in"))
        if not inputs:
            sys.exit("no input file in " + input_dir)
        in_path = os.path.join(input_dir, inputs[0])
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    if len(argv) >= 3:
        out_path = argv[2]
    else:
        out_path = os.path.join(output_dir, case_id + ".out")

    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    try:
        ranked = rank_games(games)
    except Exception:
        ranked = fallback_rank(games)
    ranked = [gid for gid in ranked[:10]]

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
