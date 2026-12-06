"""Undervisited Radar: rank eligible games likeliest to pass 100k visits in 30 days.

Approach, fitted on the 12 public practice snapshots (leave-one-snapshot-out
mean score 0.72 vs 0.30 for ranking by last-day visits):
- Each game's daily visits get a robust (Huber IRLS) log-linear fit, so a
  one-day spike that fades barely moves the level/slope, while sustained
  growth does. Spike size, recent slope, acceleration and residual noise
  are separate features.
- Staying power is proxied by favorites share and session length (their
  logs correlate ~0.7, i.e. one latent quality), plus interactions with
  level, slope, age and history length.
- The week kind is read from platform drift: the median robust slope of
  established games (>=25k visits). Practice drifts cluster near -0.023
  (nothing breaks out -> empty list), -0.009 (quiet -> 3 picks), 0.000
  (normal -> 5 picks) and +0.026 (viral -> 10 picks, since breakouts
  exceed the list cap and extra picks are then free).
- The score is one linear model: a ridge regression on log future visits
  (margin over the visits still needed) blended with a logistic breakout
  model, coefficients folded into a single weight vector.
"""
import glob
import json
import math
import os
import statistics
import sys

# Fitted on all 12 practice snapshots; feature order as built in features().
INTERCEPT = -5.2343
WEIGHTS = [0.4314, -0.2952, 0.8567, -0.5063, 0.6512, 0.0655, 0.0813,
           -0.1873, 0.5056, 0.0908, -1.8867, -0.1548, 2.9405, 0.1191,
           0.3296, -0.2776, 0.2117, -0.339, -0.0056, -0.3598, 0.0238,
           -0.0022, -1.5721, 0.0179, -0.0085, 0.0082, -0.005, 0.1332,
           0.4502, 0.006, 1.1, 75.643, 2.395, 0.1071, -0.9379, 0.4937,
           1.2406, 1.245, 0.5441, -0.1264, -0.0334, 0.1822, 0.0382,
           4.2943, 0.0615, 2.576, -0.7991, 1.7147, -0.0098, 18.9308,
           -0.2688]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def robust_fit(daily):
    """Huber-IRLS log-linear fit over nonzero days.

    Returns (fitted log level on the last day, slope, residual scale,
    clipped last residual). Spike days get down-weighted, not deleted.
    """
    pts = [(i, math.log(v + 3)) for i, v in enumerate(daily) if v > 0]
    if not pts:
        return 0.0, 0.0, 0.0, 0.0
    if len(pts) == 1:
        return pts[0][1], 0.0, 0.0, 0.0
    weights = [1.0] * len(pts)
    a = b = 0.0
    for _ in range(5):
        eff = [w * w for w in weights]  # squared, as in the fitted model
        sw = sum(eff)
        mx = sum(w * x for w, (x, _) in zip(eff, pts)) / sw
        my = sum(w * y for w, (_, y) in zip(eff, pts)) / sw
        den = sum(w * (x - mx) ** 2 for w, (x, _) in zip(eff, pts))
        b = (sum(w * (x - mx) * (y - my)
                 for w, (x, y) in zip(eff, pts)) / den) if den else 0.0
        a = my - b * mx
        weights = [1.0 / max(1.0, abs(y - (a + b * x)) / 0.35)
                   for x, y in pts]
    resid = [y - (a + b * x) for x, y in pts]
    scale = math.sqrt(sum(min(r * r, 1.0) for r in resid) / len(resid))
    return a + b * (len(daily) - 1), b, scale, clip(resid[-1], -1, 1)


def plain_slope(daily, idx):
    pts = [(i, math.log(daily[i] + 3)) for i in idx if daily[i] > 0]
    if len(pts) < 2:
        return 0.0
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return (sum((x - mx) * (y - my) for x, y in pts) / den) if den else 0.0


def platform_drift(games):
    """Median slope of established games: the week-kind signal."""
    slopes = [robust_fit(g["daily_visits"])[1] for g in games
              if g["visits"] >= 25000 and g["days_since_release"] >= 14]
    return statistics.median(slopes) if len(slopes) >= 10 else 0.0


def features(g, drift):
    dv = g["daily_visits"]
    n = len(dv)
    age = g["days_since_release"]
    lvl, slope, rsd, lastr = robust_fit(dv)
    hist_days = sum(1 for v in dv if v > 0)
    s7 = plain_slope(dv, range(max(0, n - 7), n))
    s_first = plain_slope(dv, range(0, min(7, n)))
    # Largest jump over the median of the previous alive days, recent week.
    spike = 0.0
    for i in range(max(2, n - 6), n):
        prev = [v for v in dv[max(0, i - 7):i] if v > 0]
        if len(prev) >= 2:
            spike = max(spike,
                        math.log((dv[i] + 10) / (statistics.median(prev) + 10)))
    lfav = math.log((g["favorites"] + 1) / (g["visits"] + 20))
    lsess = math.log(max(g["avg_session_min"], 0.5))
    logneed = math.log(100000 - g["visits"])
    growth = clip(slope, -0.06, 0.22)
    proj = (lvl + math.log(sum(math.exp(growth * t) for t in range(1, 31)))
            - logneed)
    m3 = sum(dv[-3:]) / min(3, n)
    young = 1.0 if age <= 5 else 0.0
    quality = (lfav + 3.05) / 0.55 + (lsess - 2.55) / 0.55
    ups = [1 if dv[i] > dv[i - 1] else 0 for i in range(1, n)
           if dv[i] > 0 and dv[i - 1] > 0]
    return [
        lvl, clip(slope, -0.3, 0.35), clip(s7, -0.3, 0.4),
        clip(s7 - s_first, -0.3, 0.3), logneed, lfav, lsess,
        math.log(age), young, min(spike, 3.5), rsd, lastr, drift, proj,
        math.log(m3 + 3) - lvl, hist_days / 14.0,
        math.log(g["visits"] + 10), slope * lsess, lfav * lsess,
        1.0 if age > 90 else 0.0, quality, quality ** 2,
        clip(slope, -0.3, 0.35) ** 2, lvl ** 2, lfav ** 2, lsess ** 2,
        young * lvl, young * quality, slope * quality, lvl * quality,
        drift * lvl, drift * slope, drift * quality,
        1.0 if spike > 1 else 0.0, 1.0 if spike > 2 else 0.0,
        math.log((dv[-1] + 10) / (max(dv[-4:]) + 10)), s_first,
        min(s_first, s7), sum(ups) / len(ups) if ups else 0.5,
        1.0 if age <= 14 else 0.0, 1.0 if age <= 30 else 0.0,
        math.log(g["favorites"] + 1), proj * quality / 4,
        slope * hist_days / 14.0, lvl * math.log(age),
        slope * hist_days / (hist_days + 2),
        s7 * min(hist_days, 7) / (min(hist_days, 7) + 2),
        1.0 if age == 1 else 0.0, quality * hist_days / 14.0,
        drift * young, math.log((g["visits"] + 10) / (sum(dv) + 10)),
    ]


def ranked_picks(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    # List length by inferred week kind; extra picks cost when the list
    # outruns the breakout count, and an empty list is the only pass in
    # a week where nothing breaks out.
    if drift < -0.018:
        keep = 0
    elif drift < -0.002:
        keep = 3
    elif drift < 0.014:
        keep = 5
    else:
        keep = 10
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats = features(g, drift)
        score = (INTERCEPT - feats[4]
                 + sum(w * x for w, x in zip(WEIGHTS, feats)))
        scored.append((-score, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:keep]]


def main():
    if len(sys.argv) >= 3:  # local testing: main.py <input> <output>
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        pairs = [(path, "/output/" + os.path.basename(path)[:-3] + ".out")
                 for path in sorted(glob.glob("/input/*.in"))]
    for src, dst in pairs:
        with open(src, encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked_picks(snapshot)}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
