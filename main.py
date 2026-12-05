#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits in the next 30 days.

Offline, deterministic, stdlib only. The approach (fitted on the kit's 12
practice snapshots; leave-one-snapshot-out CV mean nDCG 0.66, 11/12 pass at
the 0.4 bar):

* A logistic model scores every eligible game. Its strongest signals are the
  projected 30-day total (recent level times sustained growth, measured
  against the gap to 100k), the jump of the recent level over the game's
  established base (a 2.5-6x ramp is real; 10x+ is a one-day spike), steady
  growth in both halves of the 14-day window (log-slope near 0.17/day), and
  staying power (favorites share, session length).
* Two hard rejects, each with zero breakouts in all 12 practice snapshots:
  a faded spike (some day in the first 11 days at >= 1.5x the recent level)
  and a last day below 70% of the recent 3-day level (already fading).
* Slopes are measured over the nonzero days only. A young launch's leading
  zeros are days before it existed, not days of zero growth; counting them
  would fake a +0.6/day slope for every new game.
* The week's kind is read off platform drift (last-3-days / first-3-days
  total daily visits, all games and established games only). A week where
  nothing broke out drifts down, so those weeks get an empty list (worth 5
  points each, passed only by an empty list). A viral week gets the full 10
  picks; otherwise the list length follows the number of strong candidates,
  because the nDCG denominator grows with list length: a quiet week (2-4
  breakouts) is best served by 2-4 picks, not 10.

Invocation (program/v1): one run per case. The grader mounts the case's
<input>.in under /input (MAKEFUN_INPUT_DIR) and a fresh /output
(MAKEFUN_OUTPUT_DIR). With two argv paths (input, output) it runs on those
instead, for local checks.
"""
import json
import math
import os
import statistics
import sys

# Fitted logistic model. The intercept plus twelve weights, one per
# standardized feature, in the order _features() returns them. These numbers
# are the fit itself; changing any of them changes the ranking.
INTERCEPT = -4.281875
WEIGHTS = [0.347676, 0.091959, 0.159714, 0.177363, 0.402046, 0.228834,
           0.429240, -0.230751, 0.176613, 0.346817, 0.428268, 1.056435]
MEANS = [4.816252, 0.375945, 0.393316, 0.340535, 0.239719, -1.379963,
         -0.00726, -0.133185, -0.000417, 0.523379, 2.543596, 9.320833]
STDEVS = [1.546229, 0.272976, 0.284745, 0.339291, 0.285385, 1.376122,
          0.067413, 0.16056, 0.003728, 0.296127, 0.558196, 1.436487]

# Week-kind cutoffs from platform drift (last-3-days / first-3-days).
EMPTY_DRIFT_ALL, EMPTY_DRIFT_EST = 1.08, 0.93  # below both -> [].
VIRAL_DRIFT_ALL, VIRAL_DRIFT_EST = 1.70, 1.20  # at/above either -> 10 picks.
# List-length rule for ordinary weeks: K = round(1 + 0.35 * strong),
# clamped to [2, 7]; "strong" means probability >= 0.15.
K_BASE, K_PER, P_MIN, K_LO, K_HI = 1.0, 0.35, 0.15, 2, 7


def _log_slope(values):
    """Ordinary-least-squares slope of log(v + 1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _log_r2(values):
    """R^2 of the same log-linear fit: how clean the growth is, as opposed
    to noisy or spiky."""
    n = len(values)
    if n < 3:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return (sxy * sxy) / (sxx * syy)


def _bump(x, center, width):
    """Gaussian bump: 1 at the center, fading with distance. Used where the
    model wants a sweet spot rather than more-is-better."""
    z = (x - center) / width
    return math.exp(-z * z)


def _projected_total(f, shrink=0.5, gcap=0.25):
    """30-day total if the fitted growth kept going, shrunk: in practice the
    14-day slope does not sustain at full strength (the median future/level
    ratio for high-slope non-breakouts is ~0.6)."""
    g = max(0.0, min(f["s_all"], gcap)) * shrink
    level = f["last3"]
    if g <= 1e-9:
        future = level * 30.0
    else:
        future = level * ((1 + g) * ((1 + g) ** 30 - 1) / g)
    return f["vis"] + future


def _summarize(game):
    """Raw per-game quantities the features are built from."""
    d = game["daily_visits"]
    n = len(d)
    vis = game["visits"]
    last = d[-1] if n else 0
    last3 = sum(d[-3:]) / min(3, n) if n else 0
    # Slopes use the nonzero tail only: leading zeros are days before the
    # launch, not days of zero growth. A game with no nonzero day at all
    # keeps the whole window, so its slopes come out flat (zero).
    nz = sum(1 for v in d if v > 0)
    first_nz = 0
    while first_nz < n and d[first_nz] == 0:
        first_nz += 1
    dnz = d[first_nz:] if first_nz < n else d
    nnz = len(dnz)
    h = nnz // 2
    s_first = _log_slope(dnz[:h]) if h >= 2 else 0.0
    s_last = _log_slope(dnz[h:]) if nnz - h >= 2 else 0.0
    s_all = _log_slope(dnz) if nnz >= 2 else 0.0
    r2 = _log_r2(dnz) if nnz >= 3 else 0.0
    med_prev = statistics.median(d[:-3]) if n > 3 else 0
    jump = last3 / (med_prev + 1)
    past_max = max(d[:-3]) if n > 3 else (max(d) if d else 0)
    spike_fade = past_max / last3 if last3 > 0 else 0.0
    last_ratio = last / last3 if last3 > 0 else 0.0
    need_ratio = ((100000 - vis) / 30.0) / last3 if last3 > 0 else 999.0
    favr = game["favorites"] / vis if vis > 0 else 0.0
    return dict(vis=vis, last=last, last3=last3, nz=nz, s_first=s_first,
                s_last=s_last, s_all=s_all, r2=r2, jump=jump,
                spike_fade=spike_fade, last_ratio=last_ratio,
                need_ratio=need_ratio, favr=favr,
                sess=game["avg_session_min"], age=game["days_since_release"])


def _features(f):
    """The 13 model inputs, in WEIGHTS order: intercept placeholder first,
    then the twelve standardized features."""
    lv = math.log(f["last3"] + 1)
    g1 = _bump(f["s_first"], 0.17, 0.14)
    g2 = _bump(f["s_last"], 0.17, 0.14)
    # Jump over the established base: 2.5-6x is a ramp, 10x+ is a spike.
    # A launch with no established base gets a neutral value.
    jb = _bump(math.log(max(f["jump"], 0.05)), math.log(3.5), 0.55) \
        if f["nz"] >= 7 else 0.5
    nr = max(f["need_ratio"], 0.05)
    need_hi = max(0.0, math.log(nr) - math.log(8.0))
    need_lo = max(0.0, math.log(1.8) - math.log(nr))
    sp = max(0.0, f["spike_fade"] - 1.0)
    fd = max(0.0, 0.75 - f["last_ratio"])
    return [1.0, lv, g1, g2, f["r2"], jb, -need_hi, -need_lo, -sp, -fd,
            f["favr"] * 10.0, math.log(f["sess"] + 1.0),
            math.log(max(_projected_total(f), 1.0))]


def _probability(f):
    """Breakout probability from the fitted logistic model."""
    x = _features(f)
    z = INTERCEPT
    for j in range(len(WEIGHTS)):
        z += WEIGHTS[j] * (x[j + 1] - MEANS[j]) / STDEVS[j]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _platform_drift(games):
    """Last-3-days / first-3-days total daily visits, for all games and for
    established games (>= 25k visits) only."""
    tot = [0] * 14
    est = [0] * 14
    for g in games:
        d = g["daily_visits"]
        for i in range(min(14, len(d))):
            tot[i] += d[i]
            if g["visits"] >= 25000:
                est[i] += d[i]
    a0 = sum(tot[:3]) / 3
    a1 = sum(tot[-3:]) / 3
    e0 = sum(est[:3]) / 3
    e1 = sum(est[-3:]) / 3
    da = a1 / a0 if a0 > 0 else 1.0
    de = e1 / e0 if e0 > 0 else 1.0
    return da, de


def _rank(snapshot):
    games = snapshot["games"]
    probs = {}
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = _summarize(g)
        # Hard rejects: zero breakouts with either in 12 practice snapshots.
        if f["spike_fade"] >= 1.5:
            continue
        if f["last3"] > 0 and f["last"] < 0.7 * f["last3"]:
            continue
        probs[g["id"]] = _probability(f)
    ranked = sorted(probs, key=lambda k: -probs[k])
    if len(games) < 50:
        # Tiny example (ex1): drift is meaningless with 2 games.
        return ranked[:10]
    da, de = _platform_drift(games)
    if da < EMPTY_DRIFT_ALL and de < EMPTY_DRIFT_EST:
        return []
    if da >= VIRAL_DRIFT_ALL or de >= VIRAL_DRIFT_EST:
        return ranked[:10]
    strong = sum(1 for v in probs.values() if v >= P_MIN)
    k = int(round(K_BASE + K_PER * strong))
    k = max(K_LO, min(K_HI, k))
    return ranked[:k]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not ins:
            return
        in_path = os.path.join(in_dir, ins[0])
        out_path = os.path.join(out_dir, ins[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = _rank(snap)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
