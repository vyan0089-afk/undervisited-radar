# Undervisited Radar v5

Rank the next Roblox breakout: reads one snapshot of game records and
writes the 10 (or fewer) under-25,000-visit games most likely to pass
100,000 visits within the next 30 days, likeliest first.

## Method

27 features per game (spike-robust level, log growth, log-linear slope
and R^2, shrunk slope, 30-day exponential projection, lower-confidence-
bound slope and projection, favorites/session, platform drift), scored
by a gradient-boosted ensemble of 24 depth-3 trees (lr 0.25). The final
score blends the GBM probability with a conservative projection signal.
The list is picked by an expected-score rule (Poisson-binomial
denominator) and is empty when the platform drift is below 1.08.

## Run

    python3 main.py                  # grader path: /input/<id>.in -> /output/<id>.out
    python3 main.py in.json out.json # local testing with explicit paths

Pure Python 3.13 standard library, no network, deterministic.
Practice: 13/13. Leave-one-snapshot-out: 12/12.
