#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games by 30-day breakout likelihood.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
directory and writes {"ranked": [...]} to the output directory: the eligible
games (visits < 25,000) most likely to pass 100,000 visits within 30 days,
likeliest first, at most 10.

Method (all weights fitted by me from the kit's 12 public practice
snapshots; nothing copied from any other entry):

  1. Per-game signals from the 14 daily counts, using only the days since
     release: recent level, log-linear growth slope and its robust
     median-of-diffs twin, trend fit, last day vs peak, favourites share,
     session length, age, growth ratios, and headroom to 100k. A capped
     level (log of daily visits, capped at 1,400) plus an over-level penalty
     rejects one-day launch spikes: no practice game above ~1,500 daily
     visits ever broke out.
  2. A ridge score over those signals.
  3. A 30-day forward-projection score: regress log(30-day gain / recent
     daily level) on the signals, then P(gain >= 100,000 - visits) under a
     normal residual. This is the "multiplier" view: breakouts gain
     ~54-3000x their current daily level, flat games only ~26x, so growth
     matters far more than level.
  4. The two rankings are blended by average normalised rank.
  5. Week kind is read off the established games (visits >= 25,000):
     their last-3-days vs first-3-days aggregate drift. Drift below 0.93
     means a no-breakout week -> answer the empty list. Drift at or above
     1.18 means a viral week -> use all 10 slots. Otherwise 3 picks, or 6
     when the 5th-highest projection probability is at least 0.15 (a flat
     top of plausible candidates means more breakouts are coming, and a
     mid drift (at or above 1.03) means a normal week with a few more
     breakouts than a quiet one -> 4 picks).

Stdlib only. Deterministic: no randomness, no wall clock, ties broken by id.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted constants. Ridge: intercept + one weight per key, features
# standardised with the mu/sd below. Multiplier model: same layout, plus a
# drift coefficient and a residual sigma for the log-multiplier.
# ---------------------------------------------------------------------------

RIDGE_KEYS = (
    "log_last3_capped", "over_level", "slope_shrunk", "med_diff", "slope7",
    "r2_gated", "last_over_peak", "last3_over_peak", "fav", "sess",
    "log_age", "growth_ratio", "level_vs_need", "log_visits", "hist_days",
    "last1_over_last3", "last3_over_prev3", "spike_ratio",
)
RIDGE_MU = {
    "log_last3_capped": 4.737656, "over_level": 0.012587,
    "slope_shrunk": 0.002403, "med_diff": 0.006865, "slope7": 0.015292,
    "r2_gated": 0.352757, "last_over_peak": 0.677333,
    "last3_over_peak": 0.665732, "fav": 0.052467, "sess": 13.898710,
    "log_age": 3.572775, "growth_ratio": 1.709626, "level_vs_need": 0.103962,
    "log_visits": 8.060291, "hist_days": 11.931613,
    "last1_over_last3": 1.009326, "last3_over_prev3": 1.445307,
    "spike_ratio": 2.070771,
}
RIDGE_SD = {
    "log_last3_capped": 1.537171, "over_level": 0.090182,
    "slope_shrunk": 0.083233, "med_diff": 0.124757, "slope7": 0.151009,
    "r2_gated": 0.336282, "last_over_peak": 0.269529,
    "last3_over_peak": 0.223249, "fav": 0.029847, "sess": 7.748136,
    "log_age": 1.581743, "growth_ratio": 1.895188, "level_vs_need": 0.170338,
    "log_visits": 1.314990, "hist_days": 4.027760,
    "last1_over_last3": 0.291322, "last3_over_prev3": 2.451418,
    "spike_ratio": 2.740095,
}
# intercept first, then one weight per RIDGE_KEYS entry, in order.
RIDGE_W = (
    0.025905, 0.005357, -0.018689, 0.010039, 0.006192, -0.004671, 0.009571,
    0.012910, 0.009092, 0.012078, 0.004960, -0.004222, 0.032678, 0.025415,
    0.005486, -0.000330, -0.003270, -0.020918, 0.004425,
)

MULT_KEYS = (
    "med_diff", "slope", "slope7", "fav", "sess", "log_age",
    "log_last3_capped", "over_level", "hist_days", "r2_gated",
    "growth_ratio", "last3_over_peak", "last3_over_prev3", "spike_ratio",
)
MULT_MU = {
    "med_diff": 0.006865, "slope": 0.015986, "slope7": 0.015292,
    "fav": 0.052467, "sess": 13.898710, "log_age": 3.572775,
    "log_last3_capped": 4.737656, "over_level": 0.012587,
    "hist_days": 11.931613, "r2_gated": 0.352757, "growth_ratio": 1.709626,
    "last3_over_peak": 0.665732, "last3_over_prev3": 1.445307,
    "spike_ratio": 2.070771,
}
MULT_SD = {
    "med_diff": 0.124757, "slope": 0.100175, "slope7": 0.151009,
    "fav": 0.029847, "sess": 7.748136, "log_age": 1.581743,
    "log_last3_capped": 1.537171, "over_level": 0.090182,
    "hist_days": 4.027760, "r2_gated": 0.336282, "growth_ratio": 1.895188,
    "last3_over_peak": 0.223249, "last3_over_prev3": 2.451418,
    "spike_ratio": 2.740095,
}
# intercept first, then one weight per MULT_KEYS entry, in order.
MULT_W = (
    2.773777, 0.179384, 0.290740, -0.365107, 0.071179, 0.060015, -0.187001,
    -0.084477, -0.063957, 0.268651, 0.032344, 0.088815, 0.381354, -0.186406,
    -0.053249,
)
MULT_DRIFT_W = 0.466068
MULT_SIGMA = 0.648636

LOG_1400 = math.log(1400.0)
DRIFT_EMPTY = 0.93    # below this, established games say: no-breakout week
DRIFT_VIRAL = 1.18    # at or above this, established games say: viral week
DRIFT_K4 = 1.03       # at or above this, a normal week -> 4 picks, not 3
FLAT_TOP_P = 0.15     # 5th-highest projection prob at/above this -> 6 picks


def game_features(g):
    """Per-game signals from the snapshot record. Only post-release days."""
    d = g["daily_visits"]
    n = len(d)
    age = g["days_since_release"]
    if age < 1:
        age = 1
    hist = d[-age:] if age < n else list(d)
    if not hist:
        hist = [0]
    m = len(hist)
    v = g["visits"]
    last3 = sum(hist[-3:]) / min(3, m)
    last7 = sum(hist[-7:]) / min(7, m)
    first3 = sum(hist[:3]) / min(3, m)
    mx = max(hist)
    logs = [math.log(x + 1.0) for x in hist]
    if m >= 2:
        mean_x = (m - 1) / 2.0
        mean_y = sum(logs) / m
        den = sum((x - mean_x) ** 2 for x in range(m))
        slope = 0.0
        if den:
            slope = sum((x - mean_x) * (y - mean_y)
                        for x, y in zip(range(m), logs)) / den
        ss_tot = sum((y - mean_y) ** 2 for y in logs)
        ss_res = sum((y - (mean_y + slope * (x - mean_x))) ** 2
                     for x, y in zip(range(m), logs))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        diffs = sorted(logs[i + 1] - logs[i] for i in range(m - 1))
        med_diff = diffs[len(diffs) // 2]
    else:
        slope = 0.0
        r2 = 0.0
        med_diff = 0.0
    # Recent 7-day log slope.
    h7 = hist[-7:]
    if len(h7) >= 2:
        logs7 = [math.log(x + 1.0) for x in h7]
        m7 = len(h7)
        mean_x7 = (m7 - 1) / 2.0
        mean_y7 = sum(logs7) / m7
        den7 = sum((x - mean_x7) ** 2 for x in range(m7))
        slope7 = 0.0
        if den7:
            slope7 = sum((x - mean_x7) * (y - mean_y7)
                         for x, y in zip(range(m7), logs7)) / den7
    else:
        slope7 = 0.0
    if m >= 6:
        prev3 = sum(hist[-6:-3]) / 3.0
        if prev3 > 0:
            last3_over_prev3 = last3 / prev3
        elif last3 > 0:
            last3_over_prev3 = 3.0
        else:
            last3_over_prev3 = 0.0
    else:
        last3_over_prev3 = 1.0
    if first3 > 0:
        growth_ratio = last3 / first3
    elif last3 > 0:
        growth_ratio = 3.0
    else:
        growth_ratio = 0.0
    if growth_ratio > 8.0:
        growth_ratio = 8.0
    need = (100000 - v) / 30.0
    log_last3 = math.log(last3 + 1.0)
    return {
        "visits": v,
        "last3": last3,
        "log_last3_capped": log_last3 if log_last3 < LOG_1400 else LOG_1400,
        "over_level": log_last3 - LOG_1400 if log_last3 > LOG_1400 else 0.0,
        "slope": slope,
        "slope7": slope7,
        "med_diff": med_diff,
        "slope_shrunk": med_diff * m / (m + 3.0),
        "r2": r2,
        "r2_gated": r2 if m >= 5 else 0.0,
        "last_over_peak": hist[-1] / mx if mx > 0 else 0.0,
        "last3_over_peak": last3 / mx if mx > 0 else 0.0,
        "fav": g["favorites"] / v if v > 0 else 0.0,
        "sess": g["avg_session_min"],
        "log_age": math.log(age),
        "growth_ratio": growth_ratio,
        "level_vs_need": last3 / need if need > 0 else 0.0,
        "log_visits": math.log(v + 1.0),
        "hist_days": m,
        "last1_over_last3": hist[-1] / last3 if last3 > 0 else 0.0,
        "last3_over_prev3": last3_over_prev3,
        "spike_ratio": mx / last3 if last3 > 0 else 1.0,
    }


def ridge_score(f):
    s = RIDGE_W[0]
    for i, k in enumerate(RIDGE_KEYS):
        s += RIDGE_W[i + 1] * (f[k] - RIDGE_MU[k]) / RIDGE_SD[k]
    return s


def mult_prob(f, drift):
    """P(30-day gain >= 100,000 - visits) from the fitted log-multiplier."""
    if f["last3"] <= 0:
        return 0.0
    m = MULT_W[0] + MULT_DRIFT_W * drift
    for i, k in enumerate(MULT_KEYS):
        m += MULT_W[i + 1] * (f[k] - MULT_MU[k]) / MULT_SD[k]
    need = (100000 - f["visits"]) / f["last3"]
    if need <= 0:
        return 1.0
    z = (math.log(need) - m) / MULT_SIGMA
    return 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))


def week_drift(games):
    """Aggregate drift of established games: last 3 days vs first 3 days."""
    est = [g for g in games if g["visits"] >= 25000]
    if len(est) < 5:
        return 1.0
    first3 = 0
    last3 = 0
    for g in est:
        d = g["daily_visits"]
        first3 += sum(d[:3])
        last3 += sum(d[-3:])
    if first3 <= 0:
        return 1.0
    return last3 / first3


def rank_snapshot(snap):
    games = snap["games"]
    drift = week_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    ridge = {}
    mult = {}
    for g in elig:
        f = game_features(g)
        ridge[g["id"]] = ridge_score(f)
        mult[g["id"]] = mult_prob(f, drift)
    # Blend the two rankings by average normalised rank (0 = best).
    ids = [g["id"] for g in elig]
    n = len(ids)
    denom = n - 1 if n > 1 else 1
    blend = {i: 0.0 for i in ids}
    for comp in (ridge, mult):
        order = sorted(ids, key=lambda i: (-comp[i], i))
        for r, i in enumerate(order):
            blend[i] += r / denom
    order = sorted(ids, key=lambda i: (blend[i], i))
    if drift >= DRIFT_VIRAL:
        k = 10
    elif n >= 5 and sorted(mult.values(), reverse=True)[4] >= FLAT_TOP_P:
        k = 6
    elif drift >= DRIFT_K4:
        k = 4
    else:
        k = 3
    return order[:min(k, n)]


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    single = None
    if len(argv) >= 3:
        if argv[1].endswith(".in"):
            single = (argv[1], argv[2])
        else:
            in_dir, out_dir = argv[1], argv[2]
    if single is not None:
        process(single[0], single[1])
        return 0
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    for name in names:
        if not name.endswith(".in"):
            continue
        process(os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
